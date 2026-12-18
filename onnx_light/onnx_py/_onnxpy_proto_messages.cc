#include "_onnxpy_proto_internal.h"

namespace onnxpy_proto_internal {

void AddProtoMessages(nb::module_ &m) {
  nb::class_<Message>(m, "Message", "Message, base class for all onnx classes").def(nb::init<>());

  PYDEFINE_PROTO(m, StringStringEntryProto)
      .PYFIELD_STR(StringStringEntryProto, key)
      .PYFIELD_STR(StringStringEntryProto, value);
  PYADD_PROTO_SERIALIZATION(StringStringEntryProto);
  nb_StringStringEntryProto.def(
      "HasField",
      [](const StringStringEntryProto &self, const std::string &field_name) -> bool {
        if (field_name == "key")
          return self.has_key();
        if (field_name == "value")
          return self.has_value();
        throw nb::attribute_error(
            ("Protocol message has no field named '" + field_name + "'").c_str());
      },
      nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.");
  DECLARE_REPEATED_FIELD_PROTO(StringStringEntryProto, rep_ssentry);
  define_repeated_field_type_proto(rep_ssentry, rep_ssentry_proto);

  PYDEFINE_PROTO(m, OperatorSetIdProto)
      .PYFIELD_STR(OperatorSetIdProto, domain)
      .PYFIELD(OperatorSetIdProto, version);
  PYADD_PROTO_SERIALIZATION(OperatorSetIdProto);
  nb_OperatorSetIdProto.def(
      "HasField",
      [](const OperatorSetIdProto &self, const std::string &field_name) -> bool {
        if (field_name == "domain")
          return self.has_domain();
        if (field_name == "version")
          return self.has_version();
        throw nb::attribute_error(
            ("Protocol message has no field named '" + field_name + "'").c_str());
      },
      nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.");
  nb_OperatorSetIdProto.def(
      "__repr__", [](OperatorSetIdProto &self) { return proto_repr_with_short_line(self); });
  DECLARE_REPEATED_FIELD_PROTO(OperatorSetIdProto, rep_osp);
  define_repeated_field_type_proto(rep_osp, rep_osp_proto);

  PYDEFINE_PROTO(m, TensorAnnotation)
      .PYFIELD_STR(TensorAnnotation, tensor_name)
      .PYFIELD(TensorAnnotation, quant_parameter_tensor_names);
  PYADD_PROTO_SERIALIZATION(TensorAnnotation);
  nb_TensorAnnotation.def(
      "HasField",
      [](const TensorAnnotation &self, const std::string &field_name) -> bool {
        if (field_name == "tensor_name")
          return self.has_tensor_name();
        if (field_name == "quant_parameter_tensor_names")
          return self.has_quant_parameter_tensor_names();
        throw nb::attribute_error(
            ("Protocol message has no field named '" + field_name + "'").c_str());
      },
      nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.");
  DECLARE_REPEATED_FIELD_PROTO(TensorAnnotation, rep_ta);
  define_repeated_field_type_proto(rep_ta, rep_ta_proto);

  PYDEFINE_PROTO(m, IntIntListEntryProto)
      .PYFIELD(IntIntListEntryProto, key)
      .PYFIELD(IntIntListEntryProto, value);
  PYADD_PROTO_SERIALIZATION(IntIntListEntryProto);
  nb_IntIntListEntryProto.def(
      "HasField",
      [](const IntIntListEntryProto &self, const std::string &field_name) -> bool {
        if (field_name == "key")
          return self.has_key();
        if (field_name == "value")
          return self.has_value();
        throw nb::attribute_error(
            ("Protocol message has no field named '" + field_name + "'").c_str());
      },
      nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.");
  DECLARE_REPEATED_FIELD_PROTO(IntIntListEntryProto, rep_iil);
  define_repeated_field_type_proto(rep_iil, rep_iil_proto);

  PYDEFINE_PROTO(m, DeviceConfigurationProto)
      .PYFIELD_STR(DeviceConfigurationProto, name)
      .PYFIELD(DeviceConfigurationProto, num_devices)
      .PYFIELD(DeviceConfigurationProto, device);
  PYADD_PROTO_SERIALIZATION(DeviceConfigurationProto);
  nb_DeviceConfigurationProto.def(
      "HasField",
      [](const DeviceConfigurationProto &self, const std::string &field_name) -> bool {
        if (field_name == "name")
          return self.has_name();
        if (field_name == "num_devices")
          return self.has_num_devices();
        if (field_name == "device")
          return self.has_device();
        throw nb::attribute_error(
            ("Protocol message has no field named '" + field_name + "'").c_str());
      },
      nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.");
  DECLARE_REPEATED_FIELD_PROTO(DeviceConfigurationProto, rep_dcp);
  define_repeated_field_type_proto(rep_dcp, rep_dcp_proto);

  PYDEFINE_PROTO(m, SimpleShardedDimProto)
      .PYFIELD_OPTIONAL_INT(SimpleShardedDimProto, dim_value)
      .PYFIELD_STR(SimpleShardedDimProto, dim_param)
      .PYFIELD(SimpleShardedDimProto, num_shards);
  PYADD_PROTO_SERIALIZATION(SimpleShardedDimProto);
  nb_SimpleShardedDimProto.def(
      "HasField",
      [](const SimpleShardedDimProto &self, const std::string &field_name) -> bool {
        if (field_name == "dim_value")
          return self.has_dim_value();
        if (field_name == "dim_param")
          return self.has_dim_param();
        if (field_name == "num_shards")
          return self.has_num_shards();
        throw nb::attribute_error(
            ("Protocol message has no field named '" + field_name + "'").c_str());
      },
      nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.");
  DECLARE_REPEATED_FIELD_PROTO(SimpleShardedDimProto, rep_ssdp);
  define_repeated_field_type_proto(rep_ssdp, rep_ssdp_proto);

  PYDEFINE_PROTO(m, ShardedDimProto)
      .PYFIELD(ShardedDimProto, axis)
      .PYFIELD(ShardedDimProto, simple_sharding);
  PYADD_PROTO_SERIALIZATION(ShardedDimProto);
  nb_ShardedDimProto.def(
      "HasField",
      [](const ShardedDimProto &self, const std::string &field_name) -> bool {
        if (field_name == "axis")
          return self.has_axis();
        if (field_name == "simple_sharding")
          return self.has_simple_sharding();
        throw nb::attribute_error(
            ("Protocol message has no field named '" + field_name + "'").c_str());
      },
      nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.");
  DECLARE_REPEATED_FIELD_PROTO(ShardedDimProto, rep_sdp);
  define_repeated_field_type_proto(rep_sdp, rep_sdp_proto);

  PYDEFINE_PROTO(m, ShardingSpecProto)
      .PYFIELD_STR(ShardingSpecProto, tensor_name)
      .PYFIELD(ShardingSpecProto, device)
      .PYFIELD(ShardingSpecProto, index_to_device_group_map)
      .PYFIELD(ShardingSpecProto, sharded_dim);
  PYADD_PROTO_SERIALIZATION(ShardingSpecProto);
  nb_ShardingSpecProto.def(
      "HasField",
      [](const ShardingSpecProto &self, const std::string &field_name) -> bool {
        if (field_name == "tensor_name")
          return self.has_tensor_name();
        if (field_name == "device")
          return self.has_device();
        if (field_name == "index_to_device_group_map")
          return self.has_index_to_device_group_map();
        if (field_name == "sharded_dim")
          return self.has_sharded_dim();
        throw nb::attribute_error(
            ("Protocol message has no field named '" + field_name + "'").c_str());
      },
      nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.");
  DECLARE_REPEATED_FIELD_PROTO(ShardingSpecProto, rep_ssp);
  define_repeated_field_type_proto(rep_ssp, rep_ssp_proto);

  PYDEFINE_PROTO(m, NodeDeviceConfigurationProto)
      .PYFIELD_STR(NodeDeviceConfigurationProto, configuration_id)
      .PYFIELD(NodeDeviceConfigurationProto, sharding_spec)
      .PYFIELD_OPTIONAL_INT(NodeDeviceConfigurationProto, pipeline_stage);
  PYADD_PROTO_SERIALIZATION(NodeDeviceConfigurationProto);
  nb_NodeDeviceConfigurationProto.def(
      "HasField",
      [](const NodeDeviceConfigurationProto &self, const std::string &field_name) -> bool {
        if (field_name == "configuration_id")
          return self.has_configuration_id();
        if (field_name == "sharding_spec")
          return self.has_sharding_spec();
        if (field_name == "pipeline_stage")
          return self.has_pipeline_stage();
        throw nb::attribute_error(
            ("Protocol message has no field named '" + field_name + "'").c_str());
      },
      nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.");
  DECLARE_REPEATED_FIELD_PROTO(NodeDeviceConfigurationProto, rep_ndcp);
  define_repeated_field_type_proto(rep_ndcp, rep_ndcp_proto);

  PYDEFINE_PROTO_WITH_SUBTYPES(m, TensorShapeProto);
  PYDEFINE_SUBPROTO(nb_TensorShapeProto, TensorShapeProto, Dimension)
      .PYFIELD_OPTIONAL_INT(TensorShapeProto::Dimension, dim_value)
      .PYFIELD_STR(TensorShapeProto::Dimension, dim_param)
      .PYFIELD_STR(TensorShapeProto::Dimension, denotation)
      .def(
          "WhichOneof",
          [](const TensorShapeProto::Dimension &self, const std::string &oneof_name) -> nb::object {
            if (oneof_name != "value")
              throw nb::value_error(
                  ("Protocol message TensorShapeProto.Dimension has no oneof field named '" +
                   oneof_name + "'.")
                      .c_str());
            if (self.has_dim_value())
              return nb::str("dim_value");
            if (self.has_dim_param())
              return nb::str("dim_param");
            return nb::none();
          },
          nb::arg("oneof_name"),
          "Returns the name of the active oneof field, or None if no field is set.")
      .def("__repr__",
           [](TensorShapeProto::Dimension &self) { return proto_repr_with_short_line(self); });
  PYADD_SUBPROTO_SERIALIZATION(TensorShapeProto, Dimension);
  nb_sub_TensorShapeProtoDimension.def(
      "HasField",
      [](const TensorShapeProto::Dimension &self, const std::string &field_name) -> bool {
        if (field_name == "dim_value")
          return self.has_dim_value();
        if (field_name == "dim_param")
          return self.has_dim_param();
        if (field_name == "denotation")
          return self.has_denotation();
        throw nb::attribute_error(
            ("Protocol message has no field named '" + field_name + "'").c_str());
      },
      nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.");
  DECLARE_REPEATED_FIELD_SUBPROTO(TensorShapeProto, Dimension, rep_tspd);
  define_repeated_field_type_proto(rep_tspd, rep_tspd_proto);
  nb_TensorShapeProto.PYFIELD(TensorShapeProto, dim);
  PYADD_PROTO_SERIALIZATION(TensorShapeProto);
  nb_TensorShapeProto.def(
      "HasField",
      [](const TensorShapeProto &self, const std::string &field_name) -> bool {
        if (field_name == "dim")
          return self.has_dim();
        throw nb::attribute_error(
            ("Protocol message has no field named '" + field_name + "'").c_str());
      },
      nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.");
  nb_TensorShapeProto.def("__repr__",
                          [](TensorShapeProto &self) { return proto_repr_with_short_line(self); });
}

} // namespace onnxpy_proto_internal
