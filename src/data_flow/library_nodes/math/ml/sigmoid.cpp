#include "sdfg/data_flow/library_nodes/math/ml/sigmoid.h"

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"

#include "sdfg/analysis/scope_analysis.h"

namespace sdfg {
namespace math {
namespace ml {

SigmoidNode::SigmoidNode(
    size_t element_id, const DebugInfo& debug_info, const graph::Vertex vertex, data_flow::DataFlowGraph& parent
)
    : ElementWiseUnaryNode(element_id, debug_info, vertex, parent, LibraryNodeType_Sigmoid, {}) {}

bool SigmoidNode::expand_operation(
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Sequence& body,
    const std::string& input_name,
    const std::string& output_name,
    const types::IType& input_type,
    const types::IType& output_type,
    const data_flow::Subset& subset
) {
    // Add code
    auto& code_block = builder.add_block(body);
    auto& input_node = builder.add_access(code_block, input_name);
    types::Scalar temp_type(output_type.primitive_type());

    std::string neg_name = builder.find_new_name("_neg");
    builder.add_container(neg_name, temp_type);
    auto& neg_access = builder.add_access(code_block, neg_name);

    std::string exp_name = builder.find_new_name("_exp");
    builder.add_container(exp_name, temp_type);
    auto& exp_access = builder.add_access(code_block, exp_name);

    std::string add_tmp_name = builder.find_new_name("_add");
    builder.add_container(add_tmp_name, temp_type);
    auto& add_access = builder.add_access(code_block, add_tmp_name);

    auto& output_node = builder.add_access(code_block, output_name);

    // -x
    {
        auto& tasklet = builder.add_tasklet(code_block, data_flow::TaskletCode::mul, "_out", {"-1.0f", "_in"});
        builder.add_computational_memlet(code_block, input_node, tasklet, "_in", subset, input_type);
        builder.add_computational_memlet(code_block, tasklet, "_out", neg_access, {}, temp_type);
    }
    // exp(-x)
    {
        auto& tasklet = builder.add_tasklet(code_block, data_flow::TaskletCode::expf, "_out", {"_in"});
        builder.add_computational_memlet(code_block, neg_access, tasklet, "_in", {}, temp_type);
        builder.add_computational_memlet(code_block, tasklet, "_out", exp_access, {}, temp_type);
    }
    // 1 + exp(-x)
    {
        auto& tasklet = builder.add_tasklet(code_block, data_flow::TaskletCode::add, "_out", {"1.0f", "_in"});
        builder.add_computational_memlet(code_block, exp_access, tasklet, "_in", {}, temp_type);
        builder.add_computational_memlet(code_block, tasklet, "_out", add_access, {}, temp_type);
    }
    // 1 / (1 + exp(-x))
    {
        auto& tasklet = builder.add_tasklet(code_block, data_flow::TaskletCode::div, "_out", {"1.0f", "_in"});
        builder.add_computational_memlet(code_block, add_access, tasklet, "_in", {}, temp_type);
        builder.add_computational_memlet(code_block, tasklet, "_out", output_node, subset, output_type);
    }

    return true;
}

std::unique_ptr<data_flow::DataFlowNode> SigmoidNode::
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph& parent) const {
    return std::unique_ptr<data_flow::DataFlowNode>(new SigmoidNode(element_id, this->debug_info(), vertex, parent));
}

} // namespace ml
} // namespace math
} // namespace sdfg
