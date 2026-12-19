#include "_onnxpy_proto_internal.h"

namespace onnxpy_proto_internal {

void AddProtoGraphs(nb::module_ &m) {
  PYDEFINE_PROTO(m, PersistentBindingProto)
      .PYFIELD_STR(PersistentBindingProto, input_name)
      .PYFIELD_STR(PersistentBindingProto, output_name);
  PYADD_PROTO_SERIALIZATION(PersistentBindingProto);
  DECLARE_REPEATED_FIELD_PROTO(PersistentBindingProto, rep_persistent_binding);
  define_repeated_field_type_proto(rep_persistent_binding, rep_persistent_binding_proto);

  PYDEFINE_PROTO(m, GraphProto)
      .PYFIELD(GraphProto, node)
      .PYFIELD_STR(GraphProto, name)
      .PYFIELD(GraphProto, initializer)
      .PYFIELD(GraphProto, sparse_initializer)
      .PYFIELD(GraphProto, extended_initializer)
      .PYFIELD(GraphProto, persistent_bindings)
      .PYFIELD_STR(GraphProto, doc_string)
      .PYFIELD(GraphProto, input)
      .PYFIELD(GraphProto, output)
      .PYFIELD(GraphProto, value_info)
      .PYFIELD(GraphProto, quantization_annotation)
      .PYFIELD(GraphProto, metadata_props);
  PYADD_PROTO_SERIALIZATION(GraphProto);
  nb_GraphProto
      .def(
          "HasField",
          [](const GraphProto &self, const std::string &field_name) -> bool {
            if (field_name == "name")
              return self.has_name();
            if (field_name == "doc_string")
              return self.has_doc_string();
            if (field_name == "node")
              return self.has_node();
            if (field_name == "initializer")
              return self.has_initializer();
            if (field_name == "sparse_initializer")
              return self.has_sparse_initializer();
            if (field_name == "extended_initializer")
              return self.has_extended_initializer();
            if (field_name == "input")
              return self.has_input();
            if (field_name == "output")
              return self.has_output();
            if (field_name == "value_info")
              return self.has_value_info();
            if (field_name == "quantization_annotation")
              return self.has_quantization_annotation();
            if (field_name == "metadata_props")
              return self.has_metadata_props();
            throw nb::attribute_error(
                ("Protocol message has no field named '" + field_name + "'").c_str());
          },
          nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.")
      .def(
          "add_input",
          [](GraphProto &self, nb::object name_or_proto, nb::object elem_type, nb::object shape,
             nb::object doc_string) -> ValueInfoProto & {
            self.input_.push_back(MakeValueInfoForPy(name_or_proto, elem_type, shape, doc_string));
            return self.input_.back();
          },
          nb::arg("name_or_proto"), nb::arg("elem_type") = nb::none(),
          nb::arg("shape") = nb::none(), nb::arg("doc_string") = nb::none(),
          nb::rv_policy::reference_internal,
          "Appends a new input and returns it. Accepts either a prebuilt ``ValueInfoProto`` or "
          "``(name, elem_type, shape)``.")
      .def(
          "add_output",
          [](GraphProto &self, nb::object name_or_proto, nb::object elem_type, nb::object shape,
             nb::object doc_string) -> ValueInfoProto & {
            self.output_.push_back(MakeValueInfoForPy(name_or_proto, elem_type, shape, doc_string));
            return self.output_.back();
          },
          nb::arg("name_or_proto"), nb::arg("elem_type") = nb::none(),
          nb::arg("shape") = nb::none(), nb::arg("doc_string") = nb::none(),
          nb::rv_policy::reference_internal,
          "Appends a new output and returns it. See :meth:`add_input`.")
      .def(
          "add_value_info",
          [](GraphProto &self, nb::object name_or_proto, nb::object elem_type, nb::object shape,
             nb::object doc_string) -> ValueInfoProto & {
            self.value_info_.push_back(
                MakeValueInfoForPy(name_or_proto, elem_type, shape, doc_string));
            return self.value_info_.back();
          },
          nb::arg("name_or_proto"), nb::arg("elem_type") = nb::none(),
          nb::arg("shape") = nb::none(), nb::arg("doc_string") = nb::none(),
          nb::rv_policy::reference_internal,
          "Appends a new intermediate value_info entry and returns it.")
      .def(
          "add_initializer",
          [](GraphProto &self, nb::object name_or_proto, nb::object array) -> TensorProto & {
            if (nb::isinstance<TensorProto>(name_or_proto)) {
              if (!array.is_none()) {
                throw nb::value_error("array must be None when a TensorProto is passed.");
              }
              self.initializer_.push_back(nb::cast<TensorProto>(name_or_proto));
            } else {
              if (array.is_none()) {
                throw nb::value_error("array is required when a name is passed.");
              }
              nb::module_ numpy_helper = ImportNumpyHelper();
              nb::object built =
                  numpy_helper.attr("from_array")(array, nb::arg("name") = name_or_proto);
              self.initializer_.push_back(nb::cast<TensorProto>(built));
            }
            return self.initializer_.back();
          },
          nb::arg("name_or_proto"), nb::arg("array") = nb::none(),
          nb::rv_policy::reference_internal,
          "Appends a new initializer and returns it. Accepts either a prebuilt ``TensorProto`` "
          "or ``(name, numpy_array)``.")
      .def(
          "add_node",
          [](GraphProto &self, nb::object op_type, nb::object inputs, nb::object outputs,
             nb::kwargs kwargs) -> NodeProto & {
            return AddNodeImpl(self, op_type, inputs, outputs, kwargs);
          },
          nb::rv_policy::reference_internal,
          "Builds a :class:`NodeProto` via ``onnx_light.onnx.helper.make_node`` (extra keyword "
          "arguments become node attributes) and appends it.")
      .def("add_metadata", &GraphProto::add_metadata, nb::arg("key"), nb::arg("value"),
           nb::rv_policy::reference_internal,
           "Sets metadata property *key* to *value*, updating an existing entry in place.");
  DECLARE_REPEATED_FIELD_PROTO(GraphProto, rep_graph);
  define_repeated_field_type_proto(rep_graph, rep_graph_proto);

  PYDEFINE_PROTO(m, FunctionProto)
      .PYFIELD_STR(FunctionProto, name)
      .PYFIELD(FunctionProto, input)
      .PYFIELD(FunctionProto, output)
      .PYFIELD(FunctionProto, attribute)
      .PYFIELD(FunctionProto, attribute_proto)
      .PYFIELD(FunctionProto, node)
      .PYFIELD_STR(FunctionProto, doc_string)
      .PYFIELD(FunctionProto, opset_import)
      .PYFIELD_STR(FunctionProto, domain)
      .PYFIELD_STR(FunctionProto, overload)
      .PYFIELD(FunctionProto, value_info)
      .PYFIELD(FunctionProto, metadata_props);
  PYADD_PROTO_SERIALIZATION(FunctionProto);
  nb_FunctionProto
      .def(
          "HasField",
          [](const FunctionProto &self, const std::string &field_name) -> bool {
            if (field_name == "name")
              return self.has_name();
            if (field_name == "doc_string")
              return self.has_doc_string();
            if (field_name == "domain")
              return self.has_domain();
            if (field_name == "overload")
              return self.has_overload();
            if (field_name == "input")
              return self.has_input();
            if (field_name == "output")
              return self.has_output();
            if (field_name == "attribute")
              return self.has_attribute();
            if (field_name == "attribute_proto")
              return self.has_attribute_proto();
            if (field_name == "node")
              return self.has_node();
            if (field_name == "opset_import")
              return self.has_opset_import();
            if (field_name == "value_info")
              return self.has_value_info();
            if (field_name == "metadata_props")
              return self.has_metadata_props();
            throw nb::attribute_error(
                ("Protocol message has no field named '" + field_name + "'").c_str());
          },
          nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.")
      .def(
          "add_input",
          [](FunctionProto &self, const std::string &name) {
            self.input_.push_back(utils::String(name));
          },
          nb::arg("name"), "Appends an input name to the function.")
      .def(
          "add_output",
          [](FunctionProto &self, const std::string &name) {
            self.output_.push_back(utils::String(name));
          },
          nb::arg("name"), "Appends an output name to the function.")
      .def(
          "add_node",
          [](FunctionProto &self, nb::object op_type, nb::object inputs, nb::object outputs,
             nb::kwargs kwargs) -> NodeProto & {
            return AddNodeImpl(self, op_type, inputs, outputs, kwargs);
          },
          nb::rv_policy::reference_internal,
          "Builds a :class:`NodeProto` via ``onnx_light.onnx.helper.make_node`` (extra keyword "
          "arguments become node attributes) and appends it.")
      .def("add_opset", &FunctionProto::add_opset, nb::arg("domain"), nb::arg("version"),
           nb::rv_policy::reference_internal, "Appends an opset import ``(domain, version)``.")
      .def("add_metadata", &FunctionProto::add_metadata, nb::arg("key"), nb::arg("value"),
           nb::rv_policy::reference_internal,
           "Sets metadata property *key* to *value*, updating an existing entry in place.");
  DECLARE_REPEATED_FIELD_PROTO(FunctionProto, rep_function);

  const auto bind_dim_ranges = [&]<typename Scope>() {
    m.def(
        "_set_dim_range",
        [](Scope &scope, const std::string &name, std::optional<int64_t> min,
           std::optional<int64_t> max,
           std::optional<int64_t> hint_max) { SetDimRange(scope, name, min, max, hint_max); },
        nb::arg("scope"), nb::arg("name"), nb::arg("min").none(), nb::arg("max").none(),
        nb::arg("hint_max").none());
    m.def("_get_dim_ranges", [](const Scope &scope) {
      nb::dict result;
      for (const auto &[name, range] : ReadDimRanges(scope))
        result[nb::cast(name)] =
            nb::make_tuple(range.min, nb::cast(range.max), nb::cast(range.hint_max));
      return result;
    });
  };
  bind_dim_ranges.operator()<GraphProto>();
  bind_dim_ranges.operator()<FunctionProto>();
  m.def("_validate_graph_dim_ranges", [](const GraphProto &graph) { ValidateDimRanges(graph); });

  PYDEFINE_PROTO(m, LocalRewritingProto)
      .PYFIELD_STR(LocalRewritingProto, pattern_name)
      .PYFIELD(LocalRewritingProto, graph_path)
      .PYFIELD(LocalRewritingProto, matched_nodes)
      .PYFIELD(LocalRewritingProto, removed_initializers)
      .PYFIELD(LocalRewritingProto, removed_extended_initializers)
      .PYFIELD(LocalRewritingProto, added_nodes)
      .PYFIELD(LocalRewritingProto, added_nodes_positions)
      .PYFIELD(LocalRewritingProto, added_initializers)
      .PYFIELD(LocalRewritingProto, added_initializer_positions)
      .PYFIELD(LocalRewritingProto, metadata_props)
      .PYFIELD(LocalRewritingProto, initializer_calls)
      .PYFIELD(LocalRewritingProto, computed_initializer_positions);
  PYADD_PROTO_SERIALIZATION(LocalRewritingProto);
  nb_LocalRewritingProto
      .def("__repr__", [](LocalRewritingProto &self) { return proto_repr_with_short_line(self); })
      .def(
          "HasField",
          [](const LocalRewritingProto &self, const std::string &field_name) {
            if (field_name == "pattern_name")
              return self.has_pattern_name();
            throw nb::value_error(("Unknown or repeated field: " + field_name).c_str());
          },
          nb::arg("field_name"));
  DECLARE_REPEATED_FIELD_PROTO(LocalRewritingProto, rep_local_rewriting);
  define_repeated_field_type_proto(rep_local_rewriting, rep_local_rewriting_proto);

  PYDEFINE_PROTO(m, MoveNodeProto)
      .PYFIELD_OPTIONAL_INT(MoveNodeProto, from_position)
      .PYFIELD_OPTIONAL_INT(MoveNodeProto, to_position)
      .PYFIELD(MoveNodeProto, graph_path)
      .PYFIELD_STR(MoveNodeProto, function_id);
  PYADD_PROTO_SERIALIZATION(MoveNodeProto);
  nb_MoveNodeProto.def(
      "HasField",
      [](const MoveNodeProto &self, const std::string &field_name) {
        if (field_name == "from_position")
          return self.has_from_position();
        if (field_name == "to_position")
          return self.has_to_position();
        if (field_name == "function_id")
          return self.has_function_id();
        throw nb::value_error(("Unknown or repeated field: " + field_name).c_str());
      },
      nb::arg("field_name"));
  DECLARE_REPEATED_FIELD_PROTO(MoveNodeProto, rep_move_node);
  define_repeated_field_type_proto(rep_move_node, rep_move_node_proto);

  PYDEFINE_PROTO(m, RewritingProto)
      .PYFIELD(RewritingProto, rewrites)
      .PYFIELD(RewritingProto, required_opset_imports)
      .PYFIELD(RewritingProto, metadata_props)
      .PYFIELD(RewritingProto, added_functions)
      .PYFIELD(RewritingProto, replaced_function_ids)
      .PYFIELD_OPTIONAL_INT(RewritingProto, hash_before)
      .PYFIELD_OPTIONAL_INT(RewritingProto, hash_after)
      .PYFIELD(RewritingProto, moved_nodes);
  PYADD_PROTO_SERIALIZATION(RewritingProto);
  nb_RewritingProto
      .def("__repr__", [](RewritingProto &self) { return proto_repr_with_short_line(self); })
      .def(
          "HasField",
          [](const RewritingProto &self, const std::string &field_name) -> bool {
            if (field_name == "hash_before")
              return self.has_hash_before();
            if (field_name == "hash_after")
              return self.has_hash_after();
            throw nb::value_error(("Unknown or repeated field: " + field_name).c_str());
          },
          nb::arg("field_name"));
  define_repeated_field_type_proto(rep_function, rep_function_proto);
}

} // namespace onnxpy_proto_internal
