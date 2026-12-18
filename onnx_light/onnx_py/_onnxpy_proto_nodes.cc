#include "_onnxpy_proto_internal.h"

namespace onnxpy_proto_internal {

void AddProtoNodes(nb::module_ &m) {
  PYDEFINE_PROTO(m, ValueInfoProto)
      .PYFIELD_STR(ValueInfoProto, name)
      .PYFIELD_OPTIONAL_PROTO(ValueInfoProto, type)
      .PYFIELD_STR(ValueInfoProto, doc_string)
      .PYFIELD(ValueInfoProto, metadata_props);
  PYADD_PROTO_SERIALIZATION(ValueInfoProto);
  nb_ValueInfoProto
      .def(
          "HasField",
          [](const ValueInfoProto &self, const std::string &field_name) -> bool {
            if (field_name == "name")
              return self.has_name();
            if (field_name == "type")
              return self.has_type();
            if (field_name == "doc_string")
              return self.has_doc_string();
            if (field_name == "metadata_props")
              return self.has_metadata_props();
            throw nb::attribute_error(
                ("Protocol message has no field named '" + field_name + "'").c_str());
          },
          nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.")
      .def("__repr__", [](ValueInfoProto &self) { return proto_repr_with_short_line(self); });
  DECLARE_REPEATED_FIELD_PROTO(ValueInfoProto, rep_vip);
  define_repeated_field_type_proto(rep_vip, rep_vip_proto);

  PYDEFINE_PROTO_WITH_SUBTYPES(m, AttributeProto);
  nb::enum_<AttributeProto::AttributeType> attribute_type(nb_AttributeProto, "AttributeType",
                                                          nb::is_arithmetic());
  attribute_type.value("UNDEFINED", AttributeProto::AttributeType::UNDEFINED)
      .value("FLOAT", AttributeProto::AttributeType::FLOAT)
      .value("INT", AttributeProto::AttributeType::INT)
      .value("STRING", AttributeProto::AttributeType::STRING)
      .value("TENSOR", AttributeProto::AttributeType::TENSOR)
      .value("GRAPH", AttributeProto::AttributeType::GRAPH)
      .value("SPARSE_TENSOR", AttributeProto::AttributeType::SPARSE_TENSOR)
      .value("FLOATS", AttributeProto::AttributeType::FLOATS)
      .value("INTS", AttributeProto::AttributeType::INTS)
      .value("STRINGS", AttributeProto::AttributeType::STRINGS)
      .value("TENSORS", AttributeProto::AttributeType::TENSORS)
      .value("GRAPHS", AttributeProto::AttributeType::GRAPHS)
      .value("SPARSE_TENSORS", AttributeProto::AttributeType::SPARSE_TENSORS)
      .value("TYPE_PROTO", AttributeProto::AttributeType::TYPE_PROTO)
      .value("TYPE_PROTOS", AttributeProto::AttributeType::TYPE_PROTOS)
      .export_values();
  attribute_type
      .def_static(
          "items",
          []() {
            return std::vector<std::pair<std::string, AttributeProto::AttributeType>>{
                {"UNDEFINED", AttributeProto::AttributeType::UNDEFINED},
                {"FLOAT", AttributeProto::AttributeType::FLOAT},
                {"INT", AttributeProto::AttributeType::INT},
                {"STRING", AttributeProto::AttributeType::STRING},
                {"TENSOR", AttributeProto::AttributeType::TENSOR},
                {"GRAPH", AttributeProto::AttributeType::GRAPH},
                {"SPARSE_TENSOR", AttributeProto::AttributeType::SPARSE_TENSOR},
                {"FLOATS", AttributeProto::AttributeType::FLOATS},
                {"INTS", AttributeProto::AttributeType::INTS},
                {"STRINGS", AttributeProto::AttributeType::STRINGS},
                {"TENSORS", AttributeProto::AttributeType::TENSORS},
                {"GRAPHS", AttributeProto::AttributeType::GRAPHS},
                {"SPARSE_TENSORS", AttributeProto::AttributeType::SPARSE_TENSORS},
            };
          },
          "Returns the list of (name, type).")
      .def_static(
          "keys",
          []() {
            return std::vector<std::string>{
                "UNDEFINED",      "FLOAT",  "INT",  "STRING",  "TENSOR",  "GRAPH",
                "SPARSE_TENSOR",  "FLOATS", "INTS", "STRINGS", "TENSORS", "GRAPHS",
                "SPARSE_TENSORS",
            };
          },
          "Returns the list of names.")
      .def_static(
          "values",
          []() {
            return std::vector<AttributeProto::AttributeType>{
                AttributeProto::AttributeType::UNDEFINED,
                AttributeProto::AttributeType::FLOAT,
                AttributeProto::AttributeType::INT,
                AttributeProto::AttributeType::STRING,
                AttributeProto::AttributeType::TENSOR,
                AttributeProto::AttributeType::GRAPH,
                AttributeProto::AttributeType::SPARSE_TENSOR,
                AttributeProto::AttributeType::FLOATS,
                AttributeProto::AttributeType::INTS,
                AttributeProto::AttributeType::STRINGS,
                AttributeProto::AttributeType::TENSORS,
                AttributeProto::AttributeType::GRAPHS,
                AttributeProto::AttributeType::SPARSE_TENSORS,
            };
          },
          "Returns the list of types.");

  nb_AttributeProto.SHORTEN_CODE(AttributeProto::AttributeType, UNDEFINED)
      .SHORTEN_CODE(AttributeProto::AttributeType, FLOAT)
      .SHORTEN_CODE(AttributeProto::AttributeType, INT)
      .SHORTEN_CODE(AttributeProto::AttributeType, STRING)
      .SHORTEN_CODE(AttributeProto::AttributeType, TENSOR)
      .SHORTEN_CODE(AttributeProto::AttributeType, GRAPH)
      .SHORTEN_CODE(AttributeProto::AttributeType, SPARSE_TENSOR)
      .SHORTEN_CODE(AttributeProto::AttributeType, FLOATS)
      .SHORTEN_CODE(AttributeProto::AttributeType, INTS)
      .SHORTEN_CODE(AttributeProto::AttributeType, STRINGS)
      .SHORTEN_CODE(AttributeProto::AttributeType, TENSORS)
      .SHORTEN_CODE(AttributeProto::AttributeType, GRAPHS)
      .SHORTEN_CODE(AttributeProto::AttributeType, SPARSE_TENSORS)
      .PYFIELD_STR(AttributeProto, name)
      .PYFIELD_STR(AttributeProto, ref_attr_name)
      .PYFIELD_STR(AttributeProto, doc_string)
      .def_prop_rw(
          "type",
          [](const AttributeProto &self) -> AttributeProto::AttributeType { return self.type_; },
          [](AttributeProto &self, nb::object obj) {
            if (nb::isinstance<nb::int_>(obj)) {
              self.type_ = static_cast<AttributeProto::AttributeType>(nb::cast<int>(obj));
            } else {
              self.type_ = nb::cast<AttributeProto::AttributeType>(obj);
            }
          },
          AttributeProto::DOC_type)
      .PYFIELD_OPTIONAL_FLOAT(AttributeProto, f)
      .PYFIELD_OPTIONAL_INT(AttributeProto, i)
      .PYFIELD_STR_AS_BYTES(AttributeProto, s)
      .PYFIELD_OPTIONAL_PROTO(AttributeProto, t)
      .PYFIELD_OPTIONAL_PROTO(AttributeProto, sparse_tensor)
      .PYFIELD_OPTIONAL_PROTO(AttributeProto, g)
      .PYFIELD_OPTIONAL_PROTO(AttributeProto, tp)
      .PYFIELD(AttributeProto, floats)
      .PYFIELD(AttributeProto, ints)
      .PYFIELD_REPEATED_STR(AttributeProto, strings)
      .PYFIELD(AttributeProto, tensors)
      .PYFIELD(AttributeProto, sparse_tensors)
      .PYFIELD(AttributeProto, graphs)
      .PYFIELD(AttributeProto, type_protos);
  PYADD_PROTO_SERIALIZATION(AttributeProto);
  nb_AttributeProto
      .def(
          "HasField",
          [](const AttributeProto &self, const std::string &field_name) -> bool {
            if (field_name == "name")
              return self.has_name();
            if (field_name == "ref_attr_name")
              return self.has_ref_attr_name();
            if (field_name == "doc_string")
              return self.has_doc_string();
            if (field_name == "f")
              return self.has_f();
            if (field_name == "i")
              return self.has_i();
            if (field_name == "s")
              return self.has_s();
            if (field_name == "t")
              return self.has_t();
            if (field_name == "sparse_tensor")
              return self.has_sparse_tensor();
            if (field_name == "g")
              return self.has_g();
            if (field_name == "tp")
              return self.has_tp();
            if (field_name == "floats")
              return self.has_floats();
            if (field_name == "ints")
              return self.has_ints();
            if (field_name == "strings")
              return self.has_strings();
            if (field_name == "tensors")
              return self.has_tensors();
            if (field_name == "sparse_tensors")
              return self.has_sparse_tensors();
            if (field_name == "graphs")
              return self.has_graphs();
            if (field_name == "type_protos")
              return self.has_type_protos();
            throw nb::attribute_error(
                ("Protocol message has no field named '" + field_name + "'").c_str());
          },
          nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.")
      .def("__repr__", [](AttributeProto &self) { return proto_repr_with_short_line(self); });
  DECLARE_REPEATED_FIELD_PROTO(AttributeProto, rep_ap);
  define_repeated_field_type_proto(rep_ap, rep_ap_proto);

  PYDEFINE_PROTO(m, NodeProto)
      .PYFIELD(NodeProto, input)
      .PYFIELD(NodeProto, output)
      .PYFIELD_STR(NodeProto, name)
      .PYFIELD_STR(NodeProto, op_type)
      .PYFIELD_STR(NodeProto, domain)
      .PYFIELD_STR(NodeProto, overload)
      .PYFIELD(NodeProto, attribute)
      .PYFIELD_STR(NodeProto, doc_string)
      .PYFIELD(NodeProto, metadata_props)
      .PYFIELD(NodeProto, device_configurations);
  PYADD_PROTO_SERIALIZATION(NodeProto);
  nb_NodeProto
      .def(
          "HasField",
          [](const NodeProto &self, const std::string &field_name) -> bool {
            if (field_name == "name")
              return self.has_name();
            if (field_name == "op_type")
              return self.has_op_type();
            if (field_name == "domain")
              return self.has_domain();
            if (field_name == "overload")
              return self.has_overload();
            if (field_name == "doc_string")
              return self.has_doc_string();
            if (field_name == "input")
              return self.has_input();
            if (field_name == "output")
              return self.has_output();
            if (field_name == "attribute")
              return self.has_attribute();
            if (field_name == "metadata_props")
              return self.has_metadata_props();
            if (field_name == "device_configurations")
              return self.has_device_configurations();
            throw nb::attribute_error(
                ("Protocol message has no field named '" + field_name + "'").c_str());
          },
          nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.")
      .def("__repr__", [](NodeProto &self) { return proto_repr_with_short_line(self); });
  nb_NodeProto
      .def(
          "set_attribute",
          [](NodeProto &self, const std::string &name, nb::object value, nb::object attr_type,
             nb::object doc_string) -> AttributeProto & {
            nb::module_ helper = ImportHelper();
            nb::object built = helper.attr("make_attribute")(
                name, value, nb::arg("doc_string") = doc_string, nb::arg("attr_type") = attr_type);
            return self.set_attribute(nb::cast<const AttributeProto &>(built));
          },
          nb::arg("name"), nb::arg("value"), nb::arg("attr_type") = nb::none(),
          nb::arg("doc_string") = nb::none(), nb::rv_policy::reference_internal,
          "Sets attribute *name* on this node to *value*, replacing an existing attribute with "
          "the same name in place. The attribute type is inferred from *value* via "
          "``onnx_light.onnx.helper.make_attribute``; pass *attr_type* to disambiguate.")
      .def("add_metadata", &NodeProto::add_metadata, nb::arg("key"), nb::arg("value"),
           nb::rv_policy::reference_internal,
           "Sets metadata property *key* to *value*, updating an existing entry in place.");
  DECLARE_REPEATED_FIELD_PROTO(NodeProto, rep_node);
  define_repeated_field_type_proto(rep_node, rep_node_proto);
}

} // namespace onnxpy_proto_internal
