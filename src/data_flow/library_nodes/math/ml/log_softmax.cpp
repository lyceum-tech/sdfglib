#include "sdfg/data_flow/library_nodes/math/ml/log_softmax.h"

#include "sdfg/analysis/analysis.h"
#include "sdfg/analysis/scope_analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"

namespace sdfg {
namespace math {
namespace ml {

LogSoftmaxNode::LogSoftmaxNode(
    size_t element_id,
    const DebugInfo &debug_info,
    const graph::Vertex vertex,
    data_flow::DataFlowGraph &parent,
    int axis
)
    : MathNode(
          element_id, debug_info, vertex, parent, LibraryNodeType_LogSoftmax, {"output"}, {"input"}, data_flow::ImplementationType_NONE
      ),
      axis_(axis) {}

void LogSoftmaxNode::validate(const Function &) const { /* TODO */ }

bool LogSoftmaxNode::expand(builder::StructuredSDFGBuilder &builder, analysis::AnalysisManager &analysis_manager) {
    auto &dataflow = this->get_parent();
    auto &block = static_cast<structured_control_flow::Block &>(*dataflow.get_parent());

    auto &scope_analysis = analysis_manager.get<analysis::ScopeAnalysis>();
    auto &parent = static_cast<structured_control_flow::Sequence &>(*scope_analysis.parent_scope(&block));

    // Locate edges
    const data_flow::Memlet *iedge_input = nullptr;
    const data_flow::Memlet *oedge_output = nullptr;
    for (const auto &edge : dataflow.in_edges(*this)) {
        if (edge.dst_conn() == "input") {
            iedge_input = &edge;
        }
    }
    for (const auto &edge : dataflow.out_edges(*this)) {
        if (edge.src_conn() == "output") {
            oedge_output = &edge;
        }
    }
    if (!iedge_input || !oedge_output) return false;

    std::string input_name = static_cast<const data_flow::AccessNode &>(iedge_input->src()).data();
    std::string output_name = static_cast<const data_flow::AccessNode &>(oedge_output->dst()).data();

    // Create new sequence before
    auto &new_sequence = builder.add_sequence_before(parent, block, block.debug_info()).first;
    structured_control_flow::Sequence *last_scope = &new_sequence;

    // Create maps over output dims, skipping the reduction axis
    data_flow::Subset domain_begin = oedge_output->begin_subset();
    data_flow::Subset domain_end = oedge_output->end_subset();
    size_t rank = domain_begin.size();
    size_t resolved_axis = axis_ >= 0
        ? static_cast<size_t>(axis_)
        : rank + axis_;

    std::vector<symbolic::Expression> full_subset(rank);
    for (size_t d = 0; d < rank; ++d) {
        if (d == resolved_axis) continue;
        std::string indvar_str = builder.find_new_name("_i");
        builder.add_container(indvar_str, types::Scalar(types::PrimitiveType::UInt64));
        auto indvar = symbolic::symbol(indvar_str);
        auto &map = builder.add_map(
            *last_scope, indvar,
            symbolic::Lt(indvar, symbolic::add(domain_end[d], symbolic::one())),
            domain_begin[d], symbolic::add(indvar, symbolic::one()),
            structured_control_flow::ScheduleType_Sequential, {}, block.debug_info()
        );
        last_scope = &map.root();
        full_subset[d] = indvar;
    }

    // Temp variables: sum_exp, max_val, shifted
    types::Scalar temp_type(types::PrimitiveType::Float);
    std::string sum_name = builder.find_new_name("_sum");
    builder.add_container(sum_name, temp_type);
    std::string max_name = builder.find_new_name("_max");
    builder.add_container(max_name, temp_type);
    std::string shifted_name = builder.find_new_name("_shifted");
    builder.add_container(shifted_name, temp_type);
    std::string exp_tmp_name = builder.find_new_name("_exp_tmp");
    builder.add_container(exp_tmp_name, temp_type);
    std::string log_sum_name = builder.find_new_name("_log_sum");
    builder.add_container(log_sum_name, temp_type);

    // Reduction axis bounds
    auto red_begin = iedge_input->begin_subset()[resolved_axis];
    auto red_end = iedge_input->end_subset()[resolved_axis];

    // === Phase 1: Find max along reduction axis ===
    {
        auto &init_block = builder.add_block(*last_scope);
        auto &init_tasklet = builder.add_tasklet(init_block, data_flow::TaskletCode::assign, "_out", {"-INFINITY"});
        auto &max_init = builder.add_access(init_block, max_name);
        builder.add_computational_memlet(init_block, init_tasklet, "_out", max_init, {}, temp_type);
    }
    {
        std::string max_red_name = builder.find_new_name("_i");
        builder.add_container(max_red_name, types::Scalar(types::PrimitiveType::UInt64));
        auto max_red_indvar = symbolic::symbol(max_red_name);
        auto &max_for = builder.add_for(
            *last_scope, max_red_indvar,
            symbolic::Lt(max_red_indvar, symbolic::add(red_end, symbolic::one())),
            red_begin, symbolic::add(max_red_indvar, symbolic::one()),
            {}, block.debug_info()
        );
        auto &max_block = builder.add_block(max_for.root());
        auto &input_acc = builder.add_access(max_block, input_name);
        auto &max_in = builder.add_access(max_block, max_name);
        auto &max_out = builder.add_access(max_block, max_name);

        full_subset[resolved_axis] = max_red_indvar;
        std::vector<symbolic::Expression> input_subset(full_subset.begin(), full_subset.end());

        auto &max_tasklet = builder.add_tasklet(max_block, data_flow::TaskletCode::max, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(max_block, max_in, max_tasklet, "_in1", {}, temp_type);
        builder.add_computational_memlet(max_block, input_acc, max_tasklet, "_in2", input_subset, iedge_input->base_type());
        builder.add_computational_memlet(max_block, max_tasklet, "_out", max_out, {}, temp_type);
    }

    // === Phase 2: Compute sum(exp(input - max)) along reduction axis ===
    {
        auto &init_block = builder.add_block(*last_scope);
        auto &init_tasklet = builder.add_tasklet(init_block, data_flow::TaskletCode::assign, "_out", {"0.0f"});
        auto &sum_init = builder.add_access(init_block, sum_name);
        builder.add_computational_memlet(init_block, init_tasklet, "_out", sum_init, {}, temp_type);
    }
    {
        std::string red_name = builder.find_new_name("_i");
        builder.add_container(red_name, types::Scalar(types::PrimitiveType::UInt64));
        auto red_indvar = symbolic::symbol(red_name);
        auto &sum_for = builder.add_for(
            *last_scope, red_indvar,
            symbolic::Lt(red_indvar, symbolic::add(red_end, symbolic::one())),
            red_begin, symbolic::add(red_indvar, symbolic::one()),
            {}, block.debug_info()
        );

        auto &code_block = builder.add_block(sum_for.root());
        auto &input_access = builder.add_access(code_block, input_name);
        auto &max_access = builder.add_access(code_block, max_name);
        auto &shifted_access = builder.add_access(code_block, shifted_name);
        auto &exp_access = builder.add_access(code_block, exp_tmp_name);
        auto &sum_in = builder.add_access(code_block, sum_name);
        auto &sum_out = builder.add_access(code_block, sum_name);

        full_subset[resolved_axis] = red_indvar;
        std::vector<symbolic::Expression> input_subset(full_subset.begin(), full_subset.end());

        // shifted = input[i] - max
        auto &sub_tasklet = builder.add_tasklet(code_block, data_flow::TaskletCode::sub, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(code_block, input_access, sub_tasklet, "_in1", input_subset, iedge_input->base_type());
        builder.add_computational_memlet(code_block, max_access, sub_tasklet, "_in2", {}, temp_type);
        builder.add_computational_memlet(code_block, sub_tasklet, "_out", shifted_access, {}, temp_type);

        // exp(shifted)
        auto &exp_tasklet = builder.add_tasklet(code_block, data_flow::TaskletCode::expf, "_out", {"_in"});
        builder.add_computational_memlet(code_block, shifted_access, exp_tasklet, "_in", {}, temp_type);
        builder.add_computational_memlet(code_block, exp_tasklet, "_out", exp_access, {}, temp_type);

        // sum += exp(shifted)
        auto &add_tasklet = builder.add_tasklet(code_block, data_flow::TaskletCode::add, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(code_block, sum_in, add_tasklet, "_in1", {}, temp_type);
        builder.add_computational_memlet(code_block, exp_access, add_tasklet, "_in2", {}, temp_type);
        builder.add_computational_memlet(code_block, add_tasklet, "_out", sum_out, {}, temp_type);
    }

    // === Phase 3: Writeback for-loop: output[i] = (input[i] - max) - log(sum_exp) ===
    {
        std::string wb_name = builder.find_new_name("_i");
        builder.add_container(wb_name, types::Scalar(types::PrimitiveType::UInt64));
        auto wb_indvar = symbolic::symbol(wb_name);
        auto &wb_for = builder.add_for(
            *last_scope, wb_indvar,
            symbolic::Lt(wb_indvar, symbolic::add(red_end, symbolic::one())),
            red_begin, symbolic::add(wb_indvar, symbolic::one()),
            {}, block.debug_info()
        );

        full_subset[resolved_axis] = wb_indvar;
        std::vector<symbolic::Expression> wb_subset(full_subset.begin(), full_subset.end());

        auto &wb_block = builder.add_block(wb_for.root());
        auto &input_access_wb = builder.add_access(wb_block, input_name);
        auto &max_access_wb = builder.add_access(wb_block, max_name);
        auto &shifted_wb = builder.add_access(wb_block, shifted_name);
        auto &sum_access_wb = builder.add_access(wb_block, sum_name);
        auto &log_sum_access = builder.add_access(wb_block, log_sum_name);
        auto &output_access_wb = builder.add_access(wb_block, output_name);

        // shifted = input[i] - max
        auto &sub_wb_tasklet = builder.add_tasklet(wb_block, data_flow::TaskletCode::sub, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(wb_block, input_access_wb, sub_wb_tasklet, "_in1", wb_subset, iedge_input->base_type());
        builder.add_computational_memlet(wb_block, max_access_wb, sub_wb_tasklet, "_in2", {}, temp_type);
        builder.add_computational_memlet(wb_block, sub_wb_tasklet, "_out", shifted_wb, {}, temp_type);

        // log(sum_exp)
        auto &log_tasklet = builder.add_tasklet(wb_block, data_flow::TaskletCode::logf, "_out", {"_in"});
        builder.add_computational_memlet(wb_block, sum_access_wb, log_tasklet, "_in", {}, temp_type);
        builder.add_computational_memlet(wb_block, log_tasklet, "_out", log_sum_access, {}, temp_type);

        // (input[i] - max) - log(sum_exp)
        auto &sub2_tasklet = builder.add_tasklet(wb_block, data_flow::TaskletCode::sub, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(wb_block, shifted_wb, sub2_tasklet, "_in1", {}, temp_type);
        builder.add_computational_memlet(wb_block, log_sum_access, sub2_tasklet, "_in2", {}, temp_type);
        builder.add_computational_memlet(wb_block, sub2_tasklet, "_out", output_access_wb, wb_subset, oedge_output->base_type());
    }

    // Cleanup old block
    builder.remove_memlet(block, *iedge_input);
    builder.remove_memlet(block, *oedge_output);
    builder.remove_node(block, *this);
    builder.remove_child(parent, block);

    return true;
}

std::unique_ptr<data_flow::DataFlowNode> LogSoftmaxNode::
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph &parent) const {
    return std::unique_ptr<data_flow::DataFlowNode>(new LogSoftmaxNode(
        element_id, this->debug_info(), vertex, parent, axis_
    ));
}

nlohmann::json LogSoftmaxNodeSerializer::serialize(const data_flow::LibraryNode &library_node) {
    const LogSoftmaxNode &node = static_cast<const LogSoftmaxNode &>(library_node);
    nlohmann::json j;

    j["code"] = node.code().value();
    j["axis"] = node.axis();

    return j;
}

data_flow::LibraryNode &LogSoftmaxNodeSerializer::deserialize(
    const nlohmann::json &j, builder::StructuredSDFGBuilder &builder, structured_control_flow::Block &parent
) {
    auto code = j["code"].get<std::string>();
    if (code != LibraryNodeType_LogSoftmax.value()) {
        throw std::runtime_error("Invalid library node code");
    }

    sdfg::serializer::JSONSerializer serializer;
    DebugInfo debug_info = serializer.json_to_debug_info(j["debug_info"]);

    auto axis = j["axis"].get<int>();

    return builder.add_library_node<LogSoftmaxNode>(parent, debug_info, axis);
}

} // namespace ml
} // namespace math
} // namespace sdfg
