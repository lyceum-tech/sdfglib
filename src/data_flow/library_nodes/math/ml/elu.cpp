#include "sdfg/data_flow/library_nodes/math/ml/elu.h"

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"

#include "sdfg/analysis/scope_analysis.h"

namespace sdfg {
namespace math {
namespace ml {

EluNode::EluNode(
    size_t element_id,
    const DebugInfo& debug_info,
    const graph::Vertex vertex,
    data_flow::DataFlowGraph& parent,
    const std::string& alpha
)
    : ElementWiseUnaryNode(element_id, debug_info, vertex, parent, LibraryNodeType_Elu, {{"alpha", alpha}}) {}

bool EluNode::expand_operation(
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Sequence& body,
    const std::string& input_name,
    const std::string& output_name,
    const types::IType& input_type,
    const types::IType& output_type,
    const data_flow::Subset& subset
) {
    // ELU(x) = max(x, 0) + min(alpha * (exp(x) - 1), 0)
    auto& code_block = builder.add_block(body);
    auto& input_node = builder.add_access(code_block, input_name);
    auto& output_node = builder.add_access(code_block, output_name);

    types::Scalar tmp_type(output_type.primitive_type());

    // Positive branch: max(x, 0)
    std::string pos_name = builder.find_new_name("_pos");
    builder.add_container(pos_name, tmp_type);
    auto& pos_access = builder.add_access(code_block, pos_name);
    {
        auto& tasklet = builder.add_tasklet(code_block, data_flow::TaskletCode::max, "_out", {"_in", "0.0f"});
        builder.add_computational_memlet(code_block, input_node, tasklet, "_in", subset, input_type);
        builder.add_computational_memlet(code_block, tasklet, "_out", pos_access, {}, tmp_type);
    }

    // Negative branch: min(alpha * (exp(x) - 1), 0)
    std::string neg_name = builder.find_new_name("_neg");
    builder.add_container(neg_name, tmp_type);
    auto& neg_access_exp = builder.add_access(code_block, neg_name);
    auto& neg_access_sub = builder.add_access(code_block, neg_name);
    auto& neg_access_mul = builder.add_access(code_block, neg_name);
    auto& neg_access_min = builder.add_access(code_block, neg_name);
    {
        auto& tasklet = builder.add_tasklet(code_block, data_flow::TaskletCode::expf, "_out", {"_in"});
        builder.add_computational_memlet(code_block, input_node, tasklet, "_in", subset, input_type);
        builder.add_computational_memlet(code_block, tasklet, "_out", neg_access_exp, {}, tmp_type);
    }
    {
        auto& tasklet = builder.add_tasklet(code_block, data_flow::TaskletCode::sub, "_out", {"_in", "1.0f"});
        builder.add_computational_memlet(code_block, neg_access_exp, tasklet, "_in", {}, tmp_type);
        builder.add_computational_memlet(code_block, tasklet, "_out", neg_access_sub, {}, tmp_type);
    }
    {
        auto& tasklet =
            builder.add_tasklet(code_block, data_flow::TaskletCode::mul, "_out", {this->attributes_.at("alpha"), "_in"});
        builder.add_computational_memlet(code_block, neg_access_sub, tasklet, "_in", {}, tmp_type);
        builder.add_computational_memlet(code_block, tasklet, "_out", neg_access_mul, {}, tmp_type);
    }
    {
        auto& tasklet = builder.add_tasklet(code_block, data_flow::TaskletCode::min, "_out", {"_in", "0.0f"});
        builder.add_computational_memlet(code_block, neg_access_mul, tasklet, "_in", {}, tmp_type);
        builder.add_computational_memlet(code_block, tasklet, "_out", neg_access_min, {}, tmp_type);
    }

    // Combine: max(x, 0) + min(alpha * (exp(x) - 1), 0)
    {
        auto& tasklet = builder.add_tasklet(code_block, data_flow::TaskletCode::add, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(code_block, pos_access, tasklet, "_in1", {}, tmp_type);
        builder.add_computational_memlet(code_block, neg_access_min, tasklet, "_in2", {}, tmp_type);
        builder.add_computational_memlet(code_block, tasklet, "_out", output_node, subset, output_type);
    }

    return true;
}

std::unique_ptr<data_flow::DataFlowNode> EluNode::
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph& parent) const {
    return std::unique_ptr<
        data_flow::DataFlowNode>(new EluNode(element_id, this->debug_info(), vertex, parent, this->attributes_.at("alpha"))
    );
}

} // namespace ml
} // namespace math
} // namespace sdfg
