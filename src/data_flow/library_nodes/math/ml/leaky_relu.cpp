#include "sdfg/data_flow/library_nodes/math/ml/leaky_relu.h"

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"

#include "sdfg/analysis/scope_analysis.h"

namespace sdfg {
namespace math {
namespace ml {

LeakyReLUNode::LeakyReLUNode(
    size_t element_id,
    const DebugInfo& debug_info,
    const graph::Vertex vertex,
    data_flow::DataFlowGraph& parent,
    const std::string& alpha
)
    : ElementWiseUnaryNode(element_id, debug_info, vertex, parent, LibraryNodeType_LeakyReLU, {{"alpha", alpha}}) {}

bool LeakyReLUNode::expand_operation(
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Sequence& body,
    const std::string& input_name,
    const std::string& output_name,
    const types::IType& input_type,
    const types::IType& output_type,
    const data_flow::Subset& subset
) {
    // LeakyReLU(x) = max(x, alpha * x)
    auto& code_block = builder.add_block(body);
    auto& input_node = builder.add_access(code_block, input_name);
    auto& output_node = builder.add_access(code_block, output_name);

    std::string tmp_name = builder.find_new_name("_tmp");
    types::Scalar tmp_type(output_type.primitive_type());
    builder.add_container(tmp_name, tmp_type);
    auto& tmp_access = builder.add_access(code_block, tmp_name);

    // alpha * x
    {
        auto& tasklet =
            builder.add_tasklet(code_block, data_flow::TaskletCode::mul, "_out", {this->attributes_.at("alpha"), "_in"});
        builder.add_computational_memlet(code_block, input_node, tasklet, "_in", subset, input_type);
        builder.add_computational_memlet(code_block, tasklet, "_out", tmp_access, {}, tmp_type);
    }
    // max(x, alpha * x)
    {
        auto& tasklet = builder.add_tasklet(code_block, data_flow::TaskletCode::max, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(code_block, input_node, tasklet, "_in1", subset, input_type);
        builder.add_computational_memlet(code_block, tmp_access, tasklet, "_in2", {}, tmp_type);
        builder.add_computational_memlet(code_block, tasklet, "_out", output_node, subset, output_type);
    }

    return true;
}

std::unique_ptr<data_flow::DataFlowNode> LeakyReLUNode::
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph& parent) const {
    return std::unique_ptr<data_flow::DataFlowNode>(
        new LeakyReLUNode(element_id, this->debug_info(), vertex, parent, this->attributes_.at("alpha"))
    );
}

} // namespace ml
} // namespace math
} // namespace sdfg
