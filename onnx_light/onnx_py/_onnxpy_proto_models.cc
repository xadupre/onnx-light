#include "_onnxpy_proto_internal.h"

namespace onnxpy_proto_internal {

void AddProtoModels(nb::module_ &m) {
  nb::bind_map<ModelProto::rewritings_t>(m, "RewritingMap");

  PYDEFINE_PROTO(m, ModelProto)
      .def("rewriting_hash", &ModelProto::RewritingHash,
           "Returns the combined positioned-node structural hash without reading weights.")
      .PYFIELD_STR(ModelProto, producer_name)
      .PYFIELD_STR(ModelProto, producer_version)
      .PYFIELD_STR(ModelProto, domain)
      .PYFIELD_OPTIONAL_INT(ModelProto, model_version)
      .PYFIELD_STR(ModelProto, doc_string)
      .PYFIELD_OPTIONAL_PROTO(ModelProto, graph)
      .PYFIELD(ModelProto, opset_import)
      .PYFIELD_OPTIONAL_INT(ModelProto, ir_version)
      .PYFIELD(ModelProto, metadata_props)
      .PYFIELD(ModelProto, functions)
      .PYFIELD(ModelProto, struct_types)
      .PYFIELD(ModelProto, configuration);
  nb_ModelProto
      .def_prop_ro(
          "rewritings",
          [](ModelProto &self) -> ModelProto::rewritings_t & { return self.ref_rewritings(); },
          nb::rv_policy::reference_internal, ModelProto::DOC_rewritings)
      .def(
          "add_rewriting",
          [](ModelProto &self, const std::string &name, const RewritingProto &rewrites) {
            self.add_rewritings(name, rewrites);
          },
          nb::arg("name"), nb::arg("rewrites"), "Adds a named plan, rejecting duplicate names.")
      .def("clear_rewritings", &ModelProto::clear_rewritings)
      .def("weight_names", &ModelProto::WeightNames,
           "Returns tensor names across all scopes; duplicate names remain ambiguous.")
      .def("is_weight_loaded", &ModelProto::IsWeightLoaded, nb::arg("name"),
           "Returns whether the uniquely named tensor has a materialized payload.")
      .def("load_weight", &ModelProto::LoadWeight, nb::arg("name"),
           "Loads one deferred tensor; returns false if already loaded.")
      .def("unload_weight", &ModelProto::UnloadWeight, nb::arg("name"),
           "Releases one tensor's payload ownership, retaining its source for reloading.")
      .def("load_weights", &ModelProto::LoadWeights,
           "Loads all deferred tensors and returns the number changed.")
      .def("unload_weights", &ModelProto::UnloadWeights,
           "Unloads all deferred tensors and returns the number changed.")
      .def("has_deferred_weights", &ModelProto::HasDeferredWeights,
           "Returns whether this model retains any deferred backing sources.")
      .def("validate_weight_save_path", &ModelProto::ValidateWeightSavePath, nb::arg("path") = "",
           "Requires loaded weights and rejects paths aliasing their backing sources.");
  PYADD_PROTO_SERIALIZATION(ModelProto);
  nb_ModelProto
      .def(
          "HasField",
          [](const ModelProto &self, const std::string &field_name) -> bool {
            if (field_name == "ir_version")
              return self.has_ir_version();
            if (field_name == "producer_name")
              return self.has_producer_name();
            if (field_name == "producer_version")
              return self.has_producer_version();
            if (field_name == "domain")
              return self.has_domain();
            if (field_name == "model_version")
              return self.has_model_version();
            if (field_name == "doc_string")
              return self.has_doc_string();
            if (field_name == "graph")
              return self.has_graph();
            if (field_name == "metadata_props")
              return self.has_metadata_props();
            if (field_name == "opset_import")
              return self.has_opset_import();
            if (field_name == "functions")
              return self.has_functions();
            if (field_name == "struct_types")
              return self.has_struct_types();
            if (field_name == "rewritings")
              return self.has_rewritings();
            if (field_name == "configuration")
              return self.has_configuration();
            throw nb::attribute_error(
                ("Protocol message has no field named '" + field_name + "'").c_str());
          },
          nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.")
      .def("__repr__", [](ModelProto &self) { return proto_repr_with_short_line(self); });
  nb_ModelProto
      .def("add_function", &ModelProto::add_function, nb::arg("function"),
           nb::rv_policy::reference_internal, "Appends a :class:`FunctionProto` and returns it.")
      .def("add_opset", &ModelProto::add_opset, nb::arg("domain"), nb::arg("version"),
           nb::rv_policy::reference_internal, "Appends an opset import ``(domain, version)``.")
      .def("add_metadata", &ModelProto::add_metadata, nb::arg("key"), nb::arg("value"),
           nb::rv_policy::reference_internal,
           "Sets metadata property *key* to *value*, updating an existing entry in place.");
#ifdef ONNX_LIGHT_HAS_OPENSSL
  nb_ModelProto
      .def(
          "SerializeToEncryptedFile",
          [](ModelProto &self, const std::string &file_path, const std::string &key,
             nb::object options, const std::string &encryption) {
            SerializeOptions opts;
            if (nb::isinstance<SerializeOptions>(options)) {
              opts = nb::cast<SerializeOptions>(options);
            }
            SaveEncryptedModel(self, file_path, key, opts, encryption);
          },
          nb::arg("name"), nb::arg("key"), nb::arg("options") = nb::none(),
          nb::arg("encryption") = "AES-256-CBC",
          "Encrypts the model and writes it to a single binary file. Supported values are "
          "\"AES-256-CBC\" (legacy ONNXCRY1), \"ChaCha20-Poly1305\" (ONNXCRY2), and "
          "\"AES-256-GCM\" (ONNXCRY3). Prefer authenticated ONNXCRY2 or ONNXCRY3.")
      .def(
          "ParseFromEncryptedFile",
          [](ModelProto &self, const std::string &file_path, const std::string &key,
             nb::object options) {
            ParseOptions opts;
            if (nb::isinstance<ParseOptions>(options)) {
              opts = nb::cast<ParseOptions>(options);
            }
            LoadEncryptedModel(self, file_path, key, opts);
          },
          nb::arg("name"), nb::arg("key"), nb::arg("options") = nb::none(),
          "Decrypts an ONNXCRY1/ONNXCRY2/ONNXCRY3 encrypted file (written by "
          "SerializeToEncryptedFile) and "
          "parses the payload into this model instance.")
      .def(
          "SerializeToEncryptedString",
          [](ModelProto &self, const std::string &key, nb::object options,
             const std::string &encryption) {
            SerializeOptions opts;
            if (nb::isinstance<SerializeOptions>(options)) {
              opts = nb::cast<SerializeOptions>(options);
            }
            const std::string blob = SaveEncryptedModelToString(self, key, opts, encryption);
            return nb::bytes(blob.data(), blob.size());
          },
          nb::arg("key"), nb::arg("options") = nb::none(), nb::arg("encryption") = "AES-256-CBC",
          "Encrypts the model and returns ciphertext bytes in ONNXCRY1 (AES-256-CBC), "
          "ONNXCRY2 (ChaCha20-Poly1305), or ONNXCRY3 (AES-256-GCM) format.")
      .def(
          "ParseFromEncryptedString",
          [](ModelProto &self, nb::bytes data, const std::string &key, nb::object options) {
            ParseOptions opts;
            if (nb::isinstance<ParseOptions>(options)) {
              opts = nb::cast<ParseOptions>(options);
            }
            const std::string blob(reinterpret_cast<const char *>(data.data()), data.size());
            LoadEncryptedModelFromString(self, blob, key, opts);
          },
          nb::arg("data"), nb::arg("key"), nb::arg("options") = nb::none(),
          "Decrypts an ONNXCRY1/ONNXCRY2/ONNXCRY3 encrypted bytes object (produced by "
          "SerializeToEncryptedString) "
          "and parses the payload into this model instance.");
#endif // ONNX_LIGHT_HAS_OPENSSL

  PYDEFINE_PROTO(m, PipelineProto)
      .def("validate_deferred_export", &PipelineProto::ValidateDeferredExport,
           "Rejects exports retaining deferred model sources before destination I/O.")
      .PYFIELD_STR(PipelineProto, name)
      .PYFIELD_STR(PipelineProto, producer_name)
      .PYFIELD_STR(PipelineProto, producer_version)
      .PYFIELD_STR(PipelineProto, domain)
      .PYFIELD_OPTIONAL_INT(PipelineProto, pipeline_version)
      .PYFIELD_STR(PipelineProto, doc_string)
      .PYFIELD_OPTIONAL_PROTO(PipelineProto, embedding)
      .PYFIELD_OPTIONAL_PROTO(PipelineProto, encoder)
      .PYFIELD_OPTIONAL_PROTO(PipelineProto, prefill)
      .PYFIELD_OPTIONAL_PROTO(PipelineProto, decode)
      .PYFIELD_OPTIONAL_INT(PipelineProto, max_new_tokens)
      .PYFIELD_OPTIONAL_FLOAT(PipelineProto, temperature)
      .PYFIELD_OPTIONAL_INT(PipelineProto, seed)
      .PYFIELD_OPTIONAL_INT(PipelineProto, pad_token_id)
      .PYFIELD_OPTIONAL_INT(PipelineProto, top_k)
      .PYFIELD_OPTIONAL_FLOAT(PipelineProto, top_p)
      .PYFIELD_STR(PipelineProto, input_ids_name)
      .PYFIELD_STR(PipelineProto, logits_name)
      .PYFIELD_STR(PipelineProto, attention_mask_name)
      .PYFIELD_STR(PipelineProto, position_ids_name)
      .PYFIELD(PipelineProto, metadata_props)
      .PYFIELD(PipelineProto, eos_token_ids);
  PYADD_PROTO_SERIALIZATION(PipelineProto);
  nb_PipelineProto
      .def(
          "HasField",
          [](const PipelineProto &self, const std::string &field_name) -> bool {
            if (field_name == "name")
              return self.has_name();
            if (field_name == "producer_name")
              return self.has_producer_name();
            if (field_name == "producer_version")
              return self.has_producer_version();
            if (field_name == "domain")
              return self.has_domain();
            if (field_name == "pipeline_version")
              return self.has_pipeline_version();
            if (field_name == "doc_string")
              return self.has_doc_string();
            if (field_name == "embedding")
              return self.has_embedding();
            if (field_name == "encoder")
              return self.has_encoder();
            if (field_name == "prefill")
              return self.has_prefill();
            if (field_name == "decode")
              return self.has_decode();
            if (field_name == "max_new_tokens")
              return self.has_max_new_tokens();
            if (field_name == "temperature")
              return self.has_temperature();
            if (field_name == "seed")
              return self.has_seed();
            if (field_name == "pad_token_id")
              return self.has_pad_token_id();
            if (field_name == "top_k")
              return self.has_top_k();
            if (field_name == "top_p")
              return self.has_top_p();
            if (field_name == "input_ids_name")
              return self.has_input_ids_name();
            if (field_name == "logits_name")
              return self.has_logits_name();
            if (field_name == "attention_mask_name")
              return self.has_attention_mask_name();
            if (field_name == "position_ids_name")
              return self.has_position_ids_name();
            if (field_name == "metadata_props")
              return self.has_metadata_props();
            if (field_name == "eos_token_ids")
              return self.has_eos_token_ids();
            throw nb::attribute_error(
                ("Protocol message has no field named '" + field_name + "'").c_str());
          },
          nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.")
      .def("__repr__", [](PipelineProto &self) { return proto_repr_with_short_line(self); });

  PYDEFINE_PROTO_WITH_SUBTYPES(m, SequenceProto);
  nb::enum_<SequenceProto::DataType>(nb_SequenceProto, "DataType", nb::is_arithmetic())
      .value("UNDEFINED", SequenceProto::DataType::UNDEFINED)
      .value("TENSOR", SequenceProto::DataType::TENSOR)
      .value("SPARSE_TENSOR", SequenceProto::DataType::SPARSE_TENSOR)
      .value("SEQUENCE", SequenceProto::DataType::SEQUENCE)
      .value("MAP", SequenceProto::DataType::MAP)
      .value("OPTIONAL", SequenceProto::DataType::OPTIONAL)
      .export_values();
  nb_SequenceProto.SHORTEN_CODE(SequenceProto::DataType, UNDEFINED)
      .SHORTEN_CODE(SequenceProto::DataType, TENSOR)
      .SHORTEN_CODE(SequenceProto::DataType, SPARSE_TENSOR)
      .SHORTEN_CODE(SequenceProto::DataType, SEQUENCE)
      .SHORTEN_CODE(SequenceProto::DataType, MAP)
      .SHORTEN_CODE(SequenceProto::DataType, OPTIONAL);
  nb_SequenceProto.PYFIELD_STR(SequenceProto, name)
      .def_prop_rw(
          "elem_type",
          [](const SequenceProto &self) -> SequenceProto::DataType { return self.elem_type_; },
          [](SequenceProto &self, nb::object obj) {
            if (nb::isinstance<nb::int_>(obj)) {
              self.elem_type_ = static_cast<SequenceProto::DataType>(nb::cast<int>(obj));
            } else {
              self.elem_type_ = nb::cast<SequenceProto::DataType>(obj);
            }
          },
          SequenceProto::DOC_elem_type)
      .PYFIELD(SequenceProto, tensor_values)
      .PYFIELD(SequenceProto, sparse_tensor_values)
      .PYFIELD(SequenceProto, sequence_values)
      .PYFIELD(SequenceProto, map_values)
      .PYFIELD(SequenceProto, optional_values);
  PYADD_PROTO_SERIALIZATION(SequenceProto);
  nb_SequenceProto.def(
      "HasField",
      [](const SequenceProto &self, const std::string &field_name) -> bool {
        if (field_name == "name")
          return self.has_name();
        if (field_name == "elem_type")
          return self.has_elem_type();
        if (field_name == "tensor_values")
          return self.has_tensor_values();
        if (field_name == "sparse_tensor_values")
          return self.has_sparse_tensor_values();
        if (field_name == "sequence_values")
          return self.has_sequence_values();
        if (field_name == "map_values")
          return self.has_map_values();
        if (field_name == "optional_values")
          return self.has_optional_values();
        throw nb::attribute_error(
            ("Protocol message has no field named '" + field_name + "'").c_str());
      },
      nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.");

  PYDEFINE_PROTO_WITH_SUBTYPES(m, MapProto);
  nb_MapProto.PYFIELD_STR(MapProto, name)
      .def_prop_rw(
          "key_type", [](const MapProto &self) -> TensorProto::DataType { return self.key_type_; },
          [](MapProto &self, nb::object obj) {
            if (nb::isinstance<nb::int_>(obj)) {
              self.key_type_ = static_cast<TensorProto::DataType>(nb::cast<int>(obj));
            } else {
              self.key_type_ = nb::cast<TensorProto::DataType>(obj);
            }
          },
          MapProto::DOC_key_type)
      .PYFIELD(MapProto, keys)
      .PYFIELD(MapProto, string_keys)
      .PYFIELD(MapProto, values);
  PYADD_PROTO_SERIALIZATION(MapProto);
  nb_MapProto.def(
      "HasField",
      [](const MapProto &self, const std::string &field_name) -> bool {
        if (field_name == "name")
          return self.has_name();
        if (field_name == "key_type")
          return self.has_key_type();
        if (field_name == "keys")
          return self.has_keys();
        if (field_name == "string_keys")
          return self.has_string_keys();
        if (field_name == "values")
          return self.has_values();
        throw nb::attribute_error(
            ("Protocol message has no field named '" + field_name + "'").c_str());
      },
      nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.");

  PYDEFINE_PROTO_WITH_SUBTYPES(m, OptionalProto);
  nb::enum_<OptionalProto::DataType>(nb_OptionalProto, "DataType", nb::is_arithmetic())
      .value("UNDEFINED", OptionalProto::DataType::UNDEFINED)
      .value("TENSOR", OptionalProto::DataType::TENSOR)
      .value("SPARSE_TENSOR", OptionalProto::DataType::SPARSE_TENSOR)
      .value("SEQUENCE", OptionalProto::DataType::SEQUENCE)
      .value("MAP", OptionalProto::DataType::MAP)
      .value("OPTIONAL", OptionalProto::DataType::OPTIONAL)
      .export_values();
  nb_OptionalProto.SHORTEN_CODE(OptionalProto::DataType, UNDEFINED)
      .SHORTEN_CODE(OptionalProto::DataType, TENSOR)
      .SHORTEN_CODE(OptionalProto::DataType, SPARSE_TENSOR)
      .SHORTEN_CODE(OptionalProto::DataType, SEQUENCE)
      .SHORTEN_CODE(OptionalProto::DataType, MAP)
      .SHORTEN_CODE(OptionalProto::DataType, OPTIONAL);
  nb_OptionalProto.PYFIELD_STR(OptionalProto, name)
      .def_prop_rw(
          "elem_type",
          [](const OptionalProto &self) -> OptionalProto::DataType { return self.elem_type_; },
          [](OptionalProto &self, nb::object obj) {
            if (nb::isinstance<nb::int_>(obj)) {
              self.elem_type_ = static_cast<OptionalProto::DataType>(nb::cast<int>(obj));
            } else {
              self.elem_type_ = nb::cast<OptionalProto::DataType>(obj);
            }
          },
          OptionalProto::DOC_elem_type)
      .PYFIELD_OPTIONAL_PROTO(OptionalProto, tensor_value)
      .PYFIELD_OPTIONAL_PROTO(OptionalProto, sparse_tensor_value)
      .PYFIELD_OPTIONAL_PROTO(OptionalProto, sequence_value)
      .PYFIELD_OPTIONAL_PROTO(OptionalProto, map_value)
      .PYFIELD_OPTIONAL_PROTO(OptionalProto, optional_value)
      .def(
          "HasField",
          [](const OptionalProto &self, const std::string &field_name) -> bool {
            if (field_name == "name")
              return self.has_name();
            if (field_name == "elem_type")
              return self.has_elem_type();
            if (field_name == "tensor_value")
              return self.has_tensor_value();
            if (field_name == "sparse_tensor_value")
              return self.has_sparse_tensor_value();
            if (field_name == "sequence_value")
              return self.has_sequence_value();
            if (field_name == "map_value")
              return self.has_map_value();
            if (field_name == "optional_value")
              return self.has_optional_value();
            throw nb::attribute_error(
                ("Protocol message has no field named '" + field_name + "'").c_str());
          },
          nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.")
      .def(
          "WhichOneof",
          [](const OptionalProto &self, const std::string &oneof_name) -> nb::object {
            if (oneof_name != "value")
              throw nb::value_error(
                  ("Protocol message OptionalProto has no oneof field named '" + oneof_name + "'.")
                      .c_str());
            if (self.has_tensor_value())
              return nb::str("tensor_value");
            if (self.has_sparse_tensor_value())
              return nb::str("sparse_tensor_value");
            if (self.has_sequence_value())
              return nb::str("sequence_value");
            if (self.has_map_value())
              return nb::str("map_value");
            if (self.has_optional_value())
              return nb::str("optional_value");
            return nb::none();
          },
          nb::arg("oneof_name"),
          "Returns the name of the field set in the oneof ``oneof_name``, or None if no field is "
          "set, following the protobuf API.");
  PYADD_PROTO_SERIALIZATION(OptionalProto);

  // -----------------------------------------------------------------------
  // Submodule `verify`: schema-free structural validation (onnx_verify.h).
  // -----------------------------------------------------------------------
  auto verify_mod = m.def_submodule(
      "verify", "Schema-free structural validation of onnx_proto messages (onnx_verify.h). "
                "Unlike onnx_light.checker.check_model, these functions do not require an "
                "operator-schema registry: they only validate internal consistency of the "
                "protobuf structure itself (required fields set, unique names, SSA form, "
                "topological node ordering, tensor payload/dtype consistency, ...). They raise "
                "ValueError on the first violation found.");

  verify_mod.def(
      "verify_value_info",
      [](const ValueInfoProto &value_info, bool is_main_graph) {
        VerifyValueInfo(value_info, is_main_graph);
      },
      nb::arg("value_info"), nb::arg("is_main_graph") = true,
      "Validates a ValueInfoProto. ``is_main_graph=False`` relaxes the 'type' field "
      "requirement, as allowed for subgraph inputs/outputs. Raises ValueError on failure.");

  verify_mod.def(
      "verify_tensor", [](const TensorProto &tensor) { VerifyTensor(tensor); }, nb::arg("tensor"),
      "Validates a TensorProto: data_type is set and the populated payload field matches "
      "the declared data_type and shape. Raises ValueError on failure.");

  verify_mod.def(
      "verify_sparse_tensor",
      [](const SparseTensorProto &sparse_tensor) { VerifySparseTensor(sparse_tensor); },
      nb::arg("sparse_tensor"),
      "Validates a SparseTensorProto: 'values' and 'indices' are individually valid tensors "
      "and 'indices' uses the required INT64 data type. Raises ValueError on failure.");

  verify_mod.def(
      "verify_attribute",
      [](const AttributeProto &attribute, bool in_function_body,
         const std::unordered_set<std::string> &scope) {
        VerifyAttribute(attribute, in_function_body, scope);
      },
      nb::arg("attribute"), nb::arg("in_function_body") = false,
      nb::arg("scope") = std::unordered_set<std::string>{},
      "Validates an AttributeProto: exactly one value field is set and matches the "
      "declared 'type'. ``scope`` lists names visible to a nested subgraph attribute "
      "(GRAPH/GRAPHS), if any. Raises ValueError on failure.");

  verify_mod.def(
      "verify_node",
      [](const NodeProto &node, bool in_function_body,
         const std::unordered_set<std::string> &scope) {
        VerifyNode(node, in_function_body, scope);
      },
      nb::arg("node"), nb::arg("in_function_body") = false,
      nb::arg("scope") = std::unordered_set<std::string>{},
      "Validates a NodeProto: 'op_type' is set, the node has at least one input or "
      "output, and attribute names are unique and individually valid. Raises ValueError "
      "on failure.");

  verify_mod.def(
      "verify_graph",
      [](const GraphProto &graph, bool is_main_graph, bool in_function_body,
         std::optional<std::unordered_set<std::string>> outer_scope) {
        VerifyGraph(graph, is_main_graph, in_function_body,
                    outer_scope.has_value() ? &*outer_scope : nullptr);
      },
      nb::arg("graph"), nb::arg("is_main_graph") = true, nb::arg("in_function_body") = false,
      nb::arg("outer_scope") = nb::none(),
      "Validates a GraphProto: unique input/initializer/output names, SSA form, "
      "topologically sorted nodes, and that every declared output is produced. "
      "``outer_scope`` lists names visible from an enclosing graph, used when validating "
      "a control-flow body subgraph. Raises ValueError on failure.");

  verify_mod.def(
      "verify_function", [](const FunctionProto &function) { VerifyFunction(function); },
      nb::arg("function"),
      "Validates a FunctionProto: 'name' is set, inputs are uniquely named, nodes are "
      "topologically sorted, and every declared output is produced. Raises ValueError on "
      "failure.");

  verify_mod.def(
      "verify_model", [](const ModelProto &model) { VerifyModel(model); }, nb::arg("model"),
      "Validates an in-memory ModelProto without an operator-schema registry: 'graph' is "
      "present, at least one opset is imported with unique domains, the main graph is "
      "structurally valid, and model-local functions are individually valid and uniquely "
      "identified by (domain, name, overload). This only checks IR-level structure; it "
      "does not check operator input/output arity or run shape inference (use "
      "onnx_light.checker.check_model for that). Raises ValueError on failure.");

  verify_mod.def(
      "verify_view",
      [](const ViewProto &view, const ModelProto *model) {
        StructTypeCatalogue catalogue;
        if (model != nullptr)
          catalogue.Build(*model);
        catalogue.ValidateView(view, model != nullptr,
                               model != nullptr && model->has_graph() ? &model->graph() : nullptr);
      },
      nb::arg("view"), nb::arg("model") = nb::none(),
      "Validates a ViewProto: column names, block types, data shapes, validity masks, "
      "dictionaries and indices. 'model' resolves the structured types and the initializers the "
      "blocks refer to; without it they are not checked. Raises ValueError on failure.");

  verify_mod.def(
      "verify_chart",
      [](const ChartProto &chart, const ModelProto *model) {
        StructTypeCatalogue catalogue;
        if (model != nullptr)
          catalogue.Build(*model);
        catalogue.ValidateChart(chart, model != nullptr,
                                model != nullptr && model->has_graph() ? &model->graph() : nullptr);
      },
      nb::arg("chart"), nb::arg("model") = nb::none(),
      "Validates a ChartProto: its type is set and its view is valid, see verify_view. Raises "
      "ValueError on failure.");

  verify_mod.def(
      "verify_pipeline", [](const PipelineProto &pipeline) { VerifyPipeline(pipeline); },
      nb::arg("pipeline"),
      "Validates an LLM PipelineProto: the prefill model is present, every contained model is "
      "structurally valid, encoder connections have compatible tensor types and shapes, "
      "generation settings are in range, and metadata keys are unique. "
      "Raises ValueError on failure.");
}

} // namespace onnxpy_proto_internal
