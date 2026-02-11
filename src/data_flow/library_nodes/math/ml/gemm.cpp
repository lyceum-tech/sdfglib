#include "sdfg/data_flow/library_nodes/math/ml/gemm.h"

#include "sdfg/analysis/analysis.h"
#include "sdfg/analysis/scope_analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"

namespace sdfg {
namespace math {
namespace ml {

GemmNode::GemmNode(
    size_t element_id,
    const DebugInfo &debug_info,
    const graph::Vertex vertex,
    data_flow::DataFlowGraph &parent,
    const std::string &alpha,
    const std::string &beta,
    bool trans_a,
    bool trans_b
)
    : MathNode(
          element_id, debug_info, vertex, parent, LibraryNodeType_Gemm, {"Y"}, {"A", "B", "C"}, data_flow::ImplementationType_NONE
      ),
      alpha_(alpha),
      beta_(beta),
      trans_a_(trans_a),
      trans_b_(trans_b) {}

void GemmNode::validate(const Function &) const { /* TODO */ }

bool GemmNode::expand(builder::StructuredSDFGBuilder &builder, analysis::AnalysisManager &analysis_manager) {
    auto &dataflow = this->get_parent();
    auto &block = static_cast<structured_control_flow::Block &>(*dataflow.get_parent());

    auto &scope_analysis = analysis_manager.get<analysis::ScopeAnalysis>();
    auto &parent = static_cast<structured_control_flow::Sequence &>(*scope_analysis.parent_scope(&block));

    // Locate edges
    const data_flow::Memlet *iedge_A = nullptr;
    const data_flow::Memlet *iedge_B = nullptr;
    const data_flow::Memlet *iedge_C = nullptr;
    const data_flow::Memlet *oedge_Y = nullptr;
    for (const auto &edge : dataflow.in_edges(*this)) {
        if (edge.dst_conn() == "A") {
            iedge_A = &edge;
        }
        if (edge.dst_conn() == "B") {
            iedge_B = &edge;
        }
        if (edge.dst_conn() == "C") {
            iedge_C = &edge;
        }
    }
    for (const auto &edge : dataflow.out_edges(*this)) {
        if (edge.src_conn() == "Y") {
            oedge_Y = &edge;
        }
    }
    if (!iedge_A || !iedge_B || !oedge_Y) return false;

    bool has_C_in = iedge_C != nullptr;

    std::string A_name = static_cast<const data_flow::AccessNode &>(iedge_A->src()).data();
    std::string B_name = static_cast<const data_flow::AccessNode &>(iedge_B->src()).data();
    std::string C_in_name = has_C_in ? static_cast<const data_flow::AccessNode &>(iedge_C->src()).data() : "";
    std::string C_out_name = static_cast<const data_flow::AccessNode &>(oedge_Y->dst()).data();

    // Create new sequence before
    auto &new_sequence = builder.add_sequence_before(parent, block, block.debug_info()).first;
    structured_control_flow::Sequence *last_scope = &new_sequence;

    // Domain: M from Y[0], N from Y[1]
    // K from A: trans_a_ ? A[0] : A[1]
    auto K_end = trans_a_ ? iedge_A->end_subset()[0] : iedge_A->end_subset()[1];

    // Create 2 maps for M, N (parallel)
    std::vector<symbolic::Expression> out_syms;
    for (size_t d = 0; d < 2; ++d) {
        std::string indvar_str = builder.find_new_name("_i");
        builder.add_container(indvar_str, types::Scalar(types::PrimitiveType::UInt64));
        auto indvar = symbolic::symbol(indvar_str);
        auto &map = builder.add_map(
            *last_scope, indvar,
            symbolic::Lt(indvar, symbolic::add(oedge_Y->end_subset()[d], symbolic::one())),
            symbolic::integer(0), symbolic::add(indvar, symbolic::one()),
            structured_control_flow::ScheduleType_Sequential, {}, block.debug_info()
        );
        last_scope = &map.root();
        out_syms.push_back(indvar);
    }

    // Accumulator temp
    std::string acc_name = builder.find_new_name("_acc");
    types::Scalar acc_type(types::PrimitiveType::Float);
    builder.add_container(acc_name, acc_type);

    // Init acc = 0
    {
        auto &init_block = builder.add_block(*last_scope);
        auto &init_tasklet = builder.add_tasklet(init_block, data_flow::TaskletCode::assign, "_out", {"0.0f"});
        auto &acc_init = builder.add_access(init_block, acc_name);
        builder.add_computational_memlet(init_block, init_tasklet, "_out", acc_init, {}, acc_type);
    }

    // K reduction for-loop
    std::string K_name = builder.find_new_name("_i");
    builder.add_container(K_name, types::Scalar(types::PrimitiveType::UInt64));
    auto K_indvar = symbolic::symbol(K_name);
    auto &K_for = builder.add_for(
        *last_scope, K_indvar,
        symbolic::Lt(K_indvar, symbolic::add(K_end, symbolic::one())),
        symbolic::integer(0), symbolic::add(K_indvar, symbolic::one()),
        {}, block.debug_info()
    );

    // Inner FMA: acc = A[m,k] * B[k,n] + acc
    {
        auto &code_block = builder.add_block(K_for.root());
        auto &A_in = builder.add_access(code_block, A_name);
        auto &B_in = builder.add_access(code_block, B_name);
        auto &acc_in = builder.add_access(code_block, acc_name);
        auto &acc_out = builder.add_access(code_block, acc_name);

        data_flow::Subset subset_A = trans_a_
            ? data_flow::Subset{K_indvar, out_syms[0]}     // A[k,m]
            : data_flow::Subset{out_syms[0], K_indvar};    // A[m,k]
        data_flow::Subset subset_B = trans_b_
            ? data_flow::Subset{out_syms[1], K_indvar}     // B[n,k]
            : data_flow::Subset{K_indvar, out_syms[1]};    // B[k,n]

        auto &fma = builder.add_tasklet(code_block, data_flow::TaskletCode::fma,
            "_out", {"_in1", "_in2", "_in3"});
        builder.add_computational_memlet(code_block, A_in, fma, "_in1", subset_A, iedge_A->base_type());
        builder.add_computational_memlet(code_block, B_in, fma, "_in2", subset_B, iedge_B->base_type());
        builder.add_computational_memlet(code_block, acc_in, fma, "_in3", {}, acc_type);
        builder.add_computational_memlet(code_block, fma, "_out", acc_out, {}, acc_type);
    }

    // Post-reduction: Y[m,n] = alpha * acc + beta * C[m,n]
    {
        auto &post_block = builder.add_block(*last_scope);
        data_flow::Subset subset_Y = {out_syms[0], out_syms[1]};

        // tmp = alpha * acc
        auto &acc_read = builder.add_access(post_block, acc_name);
        auto &mul_tasklet = builder.add_tasklet(post_block, data_flow::TaskletCode::mul,
            "_out", {alpha_, "_in"});
        builder.add_computational_memlet(post_block, acc_read, mul_tasklet, "_in", {}, acc_type);

        if (has_C_in) {
            // Y = beta * C + scaled_acc  (FMA: beta * C + scaled_acc)
            std::string scaled_name = builder.find_new_name("_scaled");
            builder.add_container(scaled_name, acc_type);
            auto &scaled_out = builder.add_access(post_block, scaled_name);
            builder.add_computational_memlet(post_block, mul_tasklet, "_out", scaled_out, {}, acc_type);

            auto &C_access = builder.add_access(post_block, C_in_name);
            auto &Y_out = builder.add_access(post_block, C_out_name);
            auto &fma_post = builder.add_tasklet(post_block, data_flow::TaskletCode::fma,
                "_out", {beta_, "_in1", "_in2"});
            builder.add_computational_memlet(post_block, C_access, fma_post, "_in1", subset_Y, oedge_Y->base_type());
            builder.add_computational_memlet(post_block, scaled_out, fma_post, "_in2", {}, acc_type);
            builder.add_computational_memlet(post_block, fma_post, "_out", Y_out, subset_Y, oedge_Y->base_type());
        } else {
            // Y = alpha * acc
            auto &Y_out = builder.add_access(post_block, C_out_name);
            builder.add_computational_memlet(post_block, mul_tasklet, "_out", Y_out, subset_Y, oedge_Y->base_type());
        }
    }

    // Cleanup old block
    builder.remove_memlet(block, *iedge_A);
    builder.remove_memlet(block, *iedge_B);
    if (has_C_in) {
        builder.remove_memlet(block, *iedge_C);
    }
    builder.remove_memlet(block, *oedge_Y);
    builder.remove_node(block, *this);
    builder.remove_child(parent, block);

    return true;
}

std::unique_ptr<data_flow::DataFlowNode> GemmNode::
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph &parent) const {
    return std::unique_ptr<data_flow::DataFlowNode>(new GemmNode(
        element_id, this->debug_info(), vertex, parent, alpha_, beta_, trans_a_, trans_b_
    ));
}

nlohmann::json GemmNodeSerializer::serialize(const data_flow::LibraryNode &library_node) {
    const GemmNode &node = static_cast<const GemmNode &>(library_node);
    nlohmann::json j;

    j["code"] = node.code().value();
    j["alpha"] = node.alpha();
    j["beta"] = node.beta();
    j["trans_a"] = node.trans_a();
    j["trans_b"] = node.trans_b();

    return j;
}

data_flow::LibraryNode &GemmNodeSerializer::deserialize(
    const nlohmann::json &j, builder::StructuredSDFGBuilder &builder, structured_control_flow::Block &parent
) {
    auto code = j["code"].get<std::string>();
    if (code != LibraryNodeType_Gemm.value()) {
        throw std::runtime_error("Invalid library node code");
    }

    sdfg::serializer::JSONSerializer serializer;
    DebugInfo debug_info = serializer.json_to_debug_info(j["debug_info"]);

    auto alpha = j["alpha"].get<std::string>();
    auto beta = j["beta"].get<std::string>();
    auto trans_a = j["trans_a"].get<bool>();
    auto trans_b = j["trans_b"].get<bool>();

    return builder.add_library_node<GemmNode>(parent, debug_info, alpha, beta, trans_a, trans_b);
}

} // namespace ml
} // namespace math
} // namespace sdfg
