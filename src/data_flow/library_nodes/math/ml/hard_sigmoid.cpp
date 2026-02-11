#include "sdfg/data_flow/library_nodes/math/ml/hard_sigmoid.h"

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"

#include "sdfg/analysis/scope_analysis.h"

namespace sdfg {
namespace math {
namespace ml {

HardSigmoidNode::HardSigmoidNode(
    size_t element_id,
    const DebugInfo& debug_info,
    const graph::Vertex vertex,
    data_flow::DataFlowGraph& parent,
    const std::string& alpha,
    const std::string& beta
)
    : ElementWiseUnaryNode(
          element_id, debug_info, vertex, parent, LibraryNodeType_HardSigmoid, {{"alpha", alpha}, {"beta", beta}}
      ) {}

bool HardSigmoidNode::expand_operation(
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

    std::string fma_tmp_name = builder.find_new_name("_fma");
    builder.add_container(fma_tmp_name, temp_type);
    auto& fma_access = builder.add_access(code_block, fma_tmp_name);

    std::string min_tmp_name = builder.find_new_name("_min");
    builder.add_container(min_tmp_name, temp_type);
    auto& min_access = builder.add_access(code_block, min_tmp_name);

    auto& output_node = builder.add_access(code_block, output_name);

    // alpha * x + beta
    {
        auto& tasklet = builder.add_tasklet(
            code_block,
            data_flow::TaskletCode::fma,
            "_out",
            {this->attributes_.at("alpha"), "_in", this->attributes_.at("beta")}
        );
        builder.add_computational_memlet(code_block, input_node, tasklet, "_in", subset, input_type);
        builder.add_computational_memlet(code_block, tasklet, "_out", fma_access, {}, temp_type);
    }
    // min(1, x)
    {
        auto& tasklet = builder.add_tasklet(code_block, data_flow::TaskletCode::min, "_out", {"1.0f", "_in"});
        builder.add_computational_memlet(code_block, fma_access, tasklet, "_in", {}, temp_type);
        builder.add_computational_memlet(code_block, tasklet, "_out", min_access, {}, temp_type);
    }
    // max(0, x)
    {
        auto& tasklet = builder.add_tasklet(code_block, data_flow::TaskletCode::max, "_out", {"0.0f", "_in"});
        builder.add_computational_memlet(code_block, min_access, tasklet, "_in", {}, temp_type);
        builder.add_computational_memlet(code_block, tasklet, "_out", output_node, subset, output_type);
    }

    return true;
}

std::unique_ptr<data_flow::DataFlowNode> HardSigmoidNode::
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph& parent) const {
    return std::unique_ptr<data_flow::DataFlowNode>(new HardSigmoidNode(
        element_id, this->debug_info(), vertex, parent, this->attributes_.at("alpha"), this->attributes_.at("beta")
    ));
}

} // namespace ml
} // namespace math
} // namespace sdfg
