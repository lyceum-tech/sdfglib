#include "sdfg/data_flow/library_nodes/math/ml/layer_normalization.h"

#include "sdfg/analysis/analysis.h"
#include "sdfg/analysis/scope_analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"

namespace sdfg {
namespace math {
namespace ml {

LayerNormalizationNode::LayerNormalizationNode(
    size_t element_id,
    const DebugInfo &debug_info,
    const graph::Vertex vertex,
    data_flow::DataFlowGraph &parent,
    int axis,
    const std::string& epsilon
)
    : MathNode(
          element_id, debug_info, vertex, parent, LibraryNodeType_LayerNormalization, {"Y"}, {"X", "Scale", "B"}, data_flow::ImplementationType_NONE
      ),
      axis_(axis), epsilon_(epsilon) {}

void LayerNormalizationNode::validate(const Function &) const { /* TODO */ }

bool LayerNormalizationNode::expand(builder::StructuredSDFGBuilder &builder, analysis::AnalysisManager &analysis_manager) {
    auto &dataflow = this->get_parent();
    auto &block = static_cast<structured_control_flow::Block &>(*dataflow.get_parent());

    auto &scope_analysis = analysis_manager.get<analysis::ScopeAnalysis>();
    auto &parent = static_cast<structured_control_flow::Sequence &>(*scope_analysis.parent_scope(&block));

    // Locate edges
    const data_flow::Memlet *iedge_input = nullptr;
    const data_flow::Memlet *iedge_scale = nullptr;
    const data_flow::Memlet *iedge_bias = nullptr;
    const data_flow::Memlet *oedge_output = nullptr;
    for (const auto &edge : dataflow.in_edges(*this)) {
        if (edge.dst_conn() == "X") {
            iedge_input = &edge;
        } else if (edge.dst_conn() == "Scale") {
            iedge_scale = &edge;
        } else if (edge.dst_conn() == "B") {
            iedge_bias = &edge;
        }
    }
    for (const auto &edge : dataflow.out_edges(*this)) {
        if (edge.src_conn() == "Y") {
            oedge_output = &edge;
        }
    }
    if (!iedge_input || !iedge_scale || !oedge_output) return false;

    std::string input_name = static_cast<const data_flow::AccessNode &>(iedge_input->src()).data();
    std::string scale_name = static_cast<const data_flow::AccessNode &>(iedge_scale->src()).data();
    std::string bias_name;
    if (iedge_bias) {
        bias_name = static_cast<const data_flow::AccessNode &>(iedge_bias->src()).data();
    }
    std::string output_name = static_cast<const data_flow::AccessNode &>(oedge_output->dst()).data();

    // Create new sequence before
    auto &new_sequence = builder.add_sequence_before(parent, block, block.debug_info()).first;
    structured_control_flow::Sequence *last_scope = &new_sequence;

    // Create maps over batch dims only (0..norm_axis-1)
    // Normalization dims (norm_axis..rank-1) will use for-loops
    data_flow::Subset domain_begin = oedge_output->begin_subset();
    data_flow::Subset domain_end = oedge_output->end_subset();
    size_t rank = domain_begin.size();
    size_t norm_axis = axis_ >= 0 ? static_cast<size_t>(axis_) : rank + axis_;

    std::vector<symbolic::Expression> batch_syms;
    structured_control_flow::Map *last_map = nullptr;
    for (size_t d = 0; d < norm_axis; ++d) {
        std::string indvar_str = builder.find_new_name("_i");
        builder.add_container(indvar_str, types::Scalar(types::PrimitiveType::UInt64));
        auto indvar = symbolic::symbol(indvar_str);
        auto init = domain_begin[d];
        auto update = symbolic::add(indvar, symbolic::one());
        auto cond = symbolic::Lt(indvar, symbolic::add(domain_end[d], symbolic::one()));
        last_map = &builder.add_map(
            *last_scope,
            indvar,
            cond,
            init,
            update,
            structured_control_flow::ScheduleType_Sequential,
            {},
            block.debug_info()
        );
        last_scope = &last_map->root();
        batch_syms.push_back(indvar);
    }

    // Initialize temp variables for mean and variance
    std::string mean_temp_name = builder.find_new_name("_mean_tmp");
    std::string var_temp_name = builder.find_new_name("_var_tmp");
    std::string count_temp_name = builder.find_new_name("_count_tmp");
    types::Scalar temp_type(types::PrimitiveType::Float);
    builder.add_container(mean_temp_name, temp_type);
    builder.add_container(var_temp_name, temp_type);
    builder.add_container(count_temp_name, temp_type);

    auto &init_block = builder.add_block(*last_scope);
    auto &init_mean_tasklet = builder.add_tasklet(init_block, data_flow::TaskletCode::assign, "_out", {"0.0f"});
    auto &init_var_tasklet = builder.add_tasklet(init_block, data_flow::TaskletCode::assign, "_out", {"0.0f"});
    auto &init_count_tasklet = builder.add_tasklet(init_block, data_flow::TaskletCode::assign, "_out", {"0.0f"});
    auto &mean_access_init = builder.add_access(init_block, mean_temp_name);
    auto &var_access_init = builder.add_access(init_block, var_temp_name);
    auto &count_access_init = builder.add_access(init_block, count_temp_name);
    builder.add_computational_memlet(init_block, init_mean_tasklet, "_out", mean_access_init, {}, temp_type);
    builder.add_computational_memlet(init_block, init_var_tasklet, "_out", var_access_init, {}, temp_type);
    builder.add_computational_memlet(init_block, init_count_tasklet, "_out", count_access_init, {}, temp_type);

    // Create nested reduction for-loops for all normalization dims (norm_axis..rank-1)
    structured_control_flow::Sequence *red_scope = last_scope;
    std::vector<symbolic::Expression> red_syms;
    for (size_t d = norm_axis; d < rank; ++d) {
        std::string red_name = builder.find_new_name("_i");
        builder.add_container(red_name, types::Scalar(types::PrimitiveType::UInt64));
        auto red_indvar = symbolic::symbol(red_name);
        auto red_init = iedge_input->begin_subset()[d];
        auto red_update = symbolic::add(red_indvar, symbolic::one());
        auto red_cond = symbolic::Lt(red_indvar, symbolic::add(iedge_input->end_subset()[d], symbolic::one()));
        auto &red_for = builder.add_for(
            *red_scope, red_indvar, red_cond, red_init, red_update, {}, block.debug_info()
        );
        red_scope = &red_for.root();
        red_syms.push_back(red_indvar);
    }

    // Build input subset for reduction: [batch_syms..., red_syms...]
    std::vector<symbolic::Expression> red_input_subset;
    for (auto &s : batch_syms) red_input_subset.push_back(s);
    for (auto &s : red_syms) red_input_subset.push_back(s);

    // Innermost reduction block: accumulate sum, sum_sq, count
    auto &compute_block = builder.add_block(*red_scope);

    auto &input_access = builder.add_access(compute_block, input_name);
    auto &mean_access_in = builder.add_access(compute_block, mean_temp_name);
    auto &mean_access_out = builder.add_access(compute_block, mean_temp_name);
    auto &var_access_in = builder.add_access(compute_block, var_temp_name);
    auto &var_access_out = builder.add_access(compute_block, var_temp_name);
    auto &count_access_in = builder.add_access(compute_block, count_temp_name);
    auto &count_access_out = builder.add_access(compute_block, count_temp_name);

    // Add to mean (reduction)
    auto &add_mean_tasklet = builder.add_tasklet(compute_block, data_flow::TaskletCode::add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(compute_block, input_access, add_mean_tasklet, "_in1", red_input_subset, iedge_input->base_type());
    builder.add_computational_memlet(compute_block, mean_access_in, add_mean_tasklet, "_in2", {}, temp_type);
    builder.add_computational_memlet(compute_block, add_mean_tasklet, "_out", mean_access_out, {}, temp_type);

    // Add to variance (reduction of squared values)
    auto &square_tasklet = builder.add_tasklet(compute_block, data_flow::TaskletCode::mul, "_out", {"_in1", "_in2"});
    std::string square_tmp_name = builder.find_new_name("_square_tmp");
    builder.add_container(square_tmp_name, temp_type);
    auto &square_temp_access = builder.add_access(compute_block, square_tmp_name);
    builder.add_computational_memlet(compute_block, input_access, square_tasklet, "_in1", red_input_subset, iedge_input->base_type());
    builder.add_computational_memlet(compute_block, input_access, square_tasklet, "_in2", red_input_subset, iedge_input->base_type());
    builder.add_computational_memlet(compute_block, square_tasklet, "_out", square_temp_access, {}, temp_type);

    auto &add_var_tasklet = builder.add_tasklet(compute_block, data_flow::TaskletCode::add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(compute_block, square_temp_access, add_var_tasklet, "_in1", {}, temp_type);
    builder.add_computational_memlet(compute_block, var_access_in, add_var_tasklet, "_in2", {}, temp_type);
    builder.add_computational_memlet(compute_block, add_var_tasklet, "_out", var_access_out, {}, temp_type);

    // Increment count
    auto &add_count_tasklet = builder.add_tasklet(compute_block, data_flow::TaskletCode::add, "_out", {"_in1", "1.0f"});
    builder.add_computational_memlet(compute_block, count_access_in, add_count_tasklet, "_in1", {}, temp_type);
    builder.add_computational_memlet(compute_block, add_count_tasklet, "_out", count_access_out, {}, temp_type);

    // Compute mean, variance, and std_dev from accumulated sums
    auto &stats_block = builder.add_block(*last_scope);

    auto &mean_access_norm = builder.add_access(stats_block, mean_temp_name);
    auto &var_access_norm = builder.add_access(stats_block, var_temp_name);
    auto &count_access_norm = builder.add_access(stats_block, count_temp_name);

    // mean = sum / count
    auto &div_mean_tasklet = builder.add_tasklet(stats_block, data_flow::TaskletCode::div, "_out", {"_in1", "_in2"});
    std::string mean_result_name = builder.find_new_name("_mean_result");
    builder.add_container(mean_result_name, temp_type);
    auto &mean_result_access = builder.add_access(stats_block, mean_result_name);
    builder.add_computational_memlet(stats_block, mean_access_norm, div_mean_tasklet, "_in1", {}, temp_type);
    builder.add_computational_memlet(stats_block, count_access_norm, div_mean_tasklet, "_in2", {}, temp_type);
    builder.add_computational_memlet(stats_block, div_mean_tasklet, "_out", mean_result_access, {}, temp_type);

    // var = sum_sq / count - mean^2
    auto &div_var_tasklet = builder.add_tasklet(stats_block, data_flow::TaskletCode::div, "_out", {"_in1", "_in2"});
    std::string var_div_name = builder.find_new_name("_var_div");
    builder.add_container(var_div_name, temp_type);
    auto &var_div_access = builder.add_access(stats_block, var_div_name);
    builder.add_computational_memlet(stats_block, var_access_norm, div_var_tasklet, "_in1", {}, temp_type);
    builder.add_computational_memlet(stats_block, count_access_norm, div_var_tasklet, "_in2", {}, temp_type);
    builder.add_computational_memlet(stats_block, div_var_tasklet, "_out", var_div_access, {}, temp_type);

    auto &square_mean_tasklet = builder.add_tasklet(stats_block, data_flow::TaskletCode::mul, "_out", {"_in", "_in"});
    std::string mean_squared_name = builder.find_new_name("_mean_squared");
    builder.add_container(mean_squared_name, temp_type);
    auto &mean_squared_access = builder.add_access(stats_block, mean_squared_name);
    builder.add_computational_memlet(stats_block, mean_result_access, square_mean_tasklet, "_in", {}, temp_type);
    builder.add_computational_memlet(stats_block, square_mean_tasklet, "_out", mean_squared_access, {}, temp_type);

    auto &sub_var_tasklet = builder.add_tasklet(stats_block, data_flow::TaskletCode::sub, "_out", {"_in1", "_in2"});
    std::string var_result_name = builder.find_new_name("_var_result");
    builder.add_container(var_result_name, temp_type);
    auto &var_result_access = builder.add_access(stats_block, var_result_name);
    builder.add_computational_memlet(stats_block, var_div_access, sub_var_tasklet, "_in1", {}, temp_type);
    builder.add_computational_memlet(stats_block, mean_squared_access, sub_var_tasklet, "_in2", {}, temp_type);
    builder.add_computational_memlet(stats_block, sub_var_tasklet, "_out", var_result_access, {}, temp_type);

    // std = sqrt(var + epsilon)
    auto &add_epsilon_tasklet = builder.add_tasklet(stats_block, data_flow::TaskletCode::add, "_out", {"_in1", epsilon_});
    std::string var_eps_name = builder.find_new_name("_var_eps");
    builder.add_container(var_eps_name, temp_type);
    auto &var_eps_access = builder.add_access(stats_block, var_eps_name);
    builder.add_computational_memlet(stats_block, var_result_access, add_epsilon_tasklet, "_in1", {}, temp_type);
    builder.add_computational_memlet(stats_block, add_epsilon_tasklet, "_out", var_eps_access, {}, temp_type);

    auto &sqrt_tasklet = builder.add_tasklet(stats_block, data_flow::TaskletCode::sqrt, "_out", {"_in"});
    std::string std_dev_name = builder.find_new_name("_std_dev");
    builder.add_container(std_dev_name, temp_type);
    auto &std_dev_access = builder.add_access(stats_block, std_dev_name);
    builder.add_computational_memlet(stats_block, var_eps_access, sqrt_tasklet, "_in", {}, temp_type);
    builder.add_computational_memlet(stats_block, sqrt_tasklet, "_out", std_dev_access, {}, temp_type);

    // Create nested writeback for-loops for normalization dims
    structured_control_flow::Sequence *wb_scope = last_scope;
    std::vector<symbolic::Expression> wb_syms;
    for (size_t d = norm_axis; d < rank; ++d) {
        std::string wb_name = builder.find_new_name("_i");
        builder.add_container(wb_name, types::Scalar(types::PrimitiveType::UInt64));
        auto wb_indvar = symbolic::symbol(wb_name);
        auto wb_init = domain_begin[d];
        auto wb_update = symbolic::add(wb_indvar, symbolic::one());
        auto wb_cond = symbolic::Lt(wb_indvar, symbolic::add(domain_end[d], symbolic::one()));
        auto &wb_for = builder.add_for(
            *wb_scope, wb_indvar, wb_cond, wb_init, wb_update, {}, block.debug_info()
        );
        wb_scope = &wb_for.root();
        wb_syms.push_back(wb_indvar);
    }

    // Full output/input subset: [batch_syms..., wb_syms...]
    std::vector<symbolic::Expression> full_subset;
    for (auto &s : batch_syms) full_subset.push_back(s);
    for (auto &s : wb_syms) full_subset.push_back(s);

    // Writeback block: normalize, scale, and bias each element
    auto &norm_block = builder.add_block(*wb_scope);

    auto &input_access_norm = builder.add_access(norm_block, input_name);
    auto &scale_access_norm = builder.add_access(norm_block, scale_name);
    auto &output_access_norm = builder.add_access(norm_block, output_name);
    auto &mean_access_wb = builder.add_access(norm_block, mean_result_name);
    auto &std_access_wb = builder.add_access(norm_block, std_dev_name);

    // Normalize: (x - mean) / std_dev
    auto &sub_norm_tasklet = builder.add_tasklet(norm_block, data_flow::TaskletCode::sub, "_out", {"_in1", "_in2"});
    std::string centered_name = builder.find_new_name("_centered");
    builder.add_container(centered_name, temp_type);
    auto &centered_access = builder.add_access(norm_block, centered_name);
    builder.add_computational_memlet(norm_block, input_access_norm, sub_norm_tasklet, "_in1", full_subset, iedge_input->base_type());
    builder.add_computational_memlet(norm_block, mean_access_wb, sub_norm_tasklet, "_in2", {}, temp_type);
    builder.add_computational_memlet(norm_block, sub_norm_tasklet, "_out", centered_access, {}, temp_type);

    auto &div_norm_tasklet = builder.add_tasklet(norm_block, data_flow::TaskletCode::div, "_out", {"_in1", "_in2"});
    std::string normalized_name = builder.find_new_name("_normalized");
    builder.add_container(normalized_name, temp_type);
    auto &normalized_access = builder.add_access(norm_block, normalized_name);
    builder.add_computational_memlet(norm_block, centered_access, div_norm_tasklet, "_in1", {}, temp_type);
    builder.add_computational_memlet(norm_block, std_access_wb, div_norm_tasklet, "_in2", {}, temp_type);
    builder.add_computational_memlet(norm_block, div_norm_tasklet, "_out", normalized_access, {}, temp_type);

    // Apply scale: scale * normalized
    auto &mul_scale_tasklet = builder.add_tasklet(norm_block, data_flow::TaskletCode::mul, "_out", {"_in1", "_in2"});
    std::string scaled_name = builder.find_new_name("_scaled");
    builder.add_container(scaled_name, temp_type);
    auto &scaled_access = builder.add_access(norm_block, scaled_name);
    builder.add_computational_memlet(norm_block, normalized_access, mul_scale_tasklet, "_in1", {}, temp_type);
    builder.add_computational_memlet(norm_block, scale_access_norm, mul_scale_tasklet, "_in2", wb_syms, iedge_scale->base_type());
    builder.add_computational_memlet(norm_block, mul_scale_tasklet, "_out", scaled_access, {}, temp_type);

    if (iedge_bias) {
        auto &bias_access_norm = builder.add_access(norm_block, bias_name);
        auto &add_bias_tasklet = builder.add_tasklet(norm_block, data_flow::TaskletCode::add, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(norm_block, scaled_access, add_bias_tasklet, "_in1", {}, temp_type);
        builder.add_computational_memlet(norm_block, bias_access_norm, add_bias_tasklet, "_in2", wb_syms, iedge_bias->base_type());
        builder.add_computational_memlet(norm_block, add_bias_tasklet, "_out", output_access_norm, full_subset, oedge_output->base_type());
    } else {
        auto &assign_tasklet = builder.add_tasklet(norm_block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder.add_computational_memlet(norm_block, scaled_access, assign_tasklet, "_in", {}, temp_type);
        builder.add_computational_memlet(norm_block, assign_tasklet, "_out", output_access_norm, full_subset, oedge_output->base_type());
    }

    // Cleanup old block
    builder.remove_memlet(block, *iedge_input);
    builder.remove_memlet(block, *iedge_scale);
    if (iedge_bias) {
        builder.remove_memlet(block, *iedge_bias);
    }
    builder.remove_memlet(block, *oedge_output);
    builder.remove_node(block, *this);
    builder.remove_child(parent, block);

    return true;
}

std::unique_ptr<data_flow::DataFlowNode> LayerNormalizationNode::
    clone(size_t element_id, const graph::Vertex vertex, data_flow::DataFlowGraph &parent) const {
    return std::unique_ptr<data_flow::DataFlowNode>(new LayerNormalizationNode(
        element_id, this->debug_info(), vertex, parent, axis_, epsilon_
    ));
}

nlohmann::json LayerNormalizationNodeSerializer::serialize(const data_flow::LibraryNode &library_node) {
    const LayerNormalizationNode &node = static_cast<const LayerNormalizationNode &>(library_node);
    nlohmann::json j;

    j["code"] = node.code().value();
    j["axis"] = node.axis();
    j["epsilon"] = node.epsilon();

    return j;
}

data_flow::LibraryNode &LayerNormalizationNodeSerializer::deserialize(
    const nlohmann::json &j, builder::StructuredSDFGBuilder &builder, structured_control_flow::Block &parent
) {
    auto code = j["code"].get<std::string>();
    if (code != LibraryNodeType_LayerNormalization.value()) {
        throw std::runtime_error("Invalid library node code");
    }

    sdfg::serializer::JSONSerializer serializer;
    DebugInfo debug_info = serializer.json_to_debug_info(j["debug_info"]);

    auto axis = j["axis"].get<int>();
    auto epsilon = j["epsilon"].get<std::string>();

    return builder.add_library_node<LayerNormalizationNode>(parent, debug_info, axis, epsilon);
}

} // namespace ml
} // namespace math
} // namespace sdfg
