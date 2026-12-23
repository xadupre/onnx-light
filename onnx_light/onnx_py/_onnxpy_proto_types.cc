#include "_onnxpy_proto_internal.h"

namespace onnxpy_proto_internal {

void AddProtoTypes(nb::module_ &m) {
  PYDEFINE_PROTO_WITH_SUBTYPES(m, TypeProto);

  PYDEFINE_PROTO_WITH_SUBTYPES2(m, TypeProto, Tensor);
  nb_sub_TypeProtoTensor
      .def_prop_rw(
          "elem_type",
          [](const TypeProto::Tensor &self) -> TensorProto::DataType { return *self.elem_type_; },
          [](TypeProto::Tensor &self, nb::object obj) {
            if (nb::isinstance<nb::int_>(obj)) {
              self.elem_type_ = static_cast<TensorProto::DataType>(nb::cast<int>(obj));
            } else {
              self.elem_type_ = nb::cast<TensorProto::DataType>(obj);
            }
          },
          TypeProto::Tensor::DOC_elem_type)
      .def("has_elem_type", &TypeProto::Tensor::has_elem_type, "Tells if 'elem_type' has a value.")
      .PYFIELD_OPTIONAL_PROTO(TypeProto::Tensor, shape);
  PYADD_SUBPROTO_SERIALIZATION(TypeProto, Tensor);
  nb_sub_TypeProtoTensor.def(
      "HasField",
      [](const TypeProto::Tensor &self, const std::string &field_name) -> bool {
        if (field_name == "elem_type")
          return self.has_elem_type();
        if (field_name == "shape")
          return self.has_shape();
        throw nb::attribute_error(
            ("Protocol message has no field named '" + field_name + "'").c_str());
      },
      nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.");

  PYDEFINE_PROTO_WITH_SUBTYPES2(m, TypeProto, SparseTensor);
  nb_sub_TypeProtoSparseTensor
      .def_prop_rw(
          "elem_type",
          [](const TypeProto::SparseTensor &self) -> TensorProto::DataType {
            return *self.elem_type_;
          },
          [](TypeProto::SparseTensor &self, nb::object obj) {
            if (nb::isinstance<nb::int_>(obj)) {
              self.elem_type_ = static_cast<TensorProto::DataType>(nb::cast<int>(obj));
            } else {
              self.elem_type_ = nb::cast<TensorProto::DataType>(obj);
            }
          },
          TypeProto::SparseTensor::DOC_elem_type)
      .def("has_elem_type", &TypeProto::SparseTensor::has_elem_type,
           "Tells if 'elem_type' has a value.")
      .PYFIELD_OPTIONAL_PROTO(TypeProto::SparseTensor, shape);
  PYADD_SUBPROTO_SERIALIZATION(TypeProto, SparseTensor);
  nb_sub_TypeProtoSparseTensor.def(
      "HasField",
      [](const TypeProto::SparseTensor &self, const std::string &field_name) -> bool {
        if (field_name == "elem_type")
          return self.has_elem_type();
        if (field_name == "shape")
          return self.has_shape();
        throw nb::attribute_error(
            ("Protocol message has no field named '" + field_name + "'").c_str());
      },
      nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.");

  PYADD_SUBPROTO_SERIALIZATION(TypeProto, SparseTensor);
  PYDEFINE_SUBPROTO(nb_TypeProto, TypeProto, Sequence)
      .PYFIELD_OPTIONAL_PROTO(TypeProto::Sequence, elem_type);
  PYADD_SUBPROTO_SERIALIZATION(TypeProto, Sequence);
  nb_sub_TypeProtoSequence.def(
      "HasField",
      [](const TypeProto::Sequence &self, const std::string &field_name) -> bool {
        if (field_name == "elem_type")
          return self.has_elem_type();
        throw nb::attribute_error(
            ("Protocol message has no field named '" + field_name + "'").c_str());
      },
      nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.");
  PYDEFINE_SUBPROTO(nb_TypeProto, TypeProto, Optional)
      .PYFIELD_OPTIONAL_PROTO(TypeProto::Optional, elem_type);
  PYADD_SUBPROTO_SERIALIZATION(TypeProto, Optional);
  nb_sub_TypeProtoOptional.def(
      "HasField",
      [](const TypeProto::Optional &self, const std::string &field_name) -> bool {
        if (field_name == "elem_type")
          return self.has_elem_type();
        throw nb::attribute_error(
            ("Protocol message has no field named '" + field_name + "'").c_str());
      },
      nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.");
  PYDEFINE_SUBPROTO(nb_TypeProto, TypeProto, Map)
      .PYFIELD(TypeProto::Map, key_type)
      .PYFIELD_OPTIONAL_PROTO(TypeProto::Map, value_type);
  PYADD_SUBPROTO_SERIALIZATION(TypeProto, Map);
  nb_sub_TypeProtoMap.def(
      "HasField",
      [](const TypeProto::Map &self, const std::string &field_name) -> bool {
        if (field_name == "key_type")
          return self.has_key_type();
        if (field_name == "value_type")
          return self.has_value_type();
        throw nb::attribute_error(
            ("Protocol message has no field named '" + field_name + "'").c_str());
      },
      nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.");
  nb_TypeProto.PYFIELD_OPTIONAL_PROTO(TypeProto, tensor_type)
      .PYFIELD_OPTIONAL_PROTO(TypeProto, sequence_type)
      .PYFIELD_OPTIONAL_PROTO(TypeProto, map_type)
      .PYFIELD_STR(TypeProto, denotation)
      .PYFIELD_OPTIONAL_PROTO(TypeProto, sparse_tensor_type)
      .PYFIELD_OPTIONAL_PROTO(TypeProto, optional_type)
      .PYFIELD_OPTIONAL_PROTO(TypeProto, struct_type)
      .PYFIELD_OPTIONAL_PROTO(TypeProto, view_type)
      .PYFIELD_OPTIONAL_PROTO(TypeProto, chart_type)
      .def(
          "WhichOneof",
          [](const TypeProto &self, const std::string &oneof_name) -> nb::object {
            if (oneof_name != "value")
              throw nb::value_error(
                  ("Protocol message TypeProto has no oneof field named '" + oneof_name + "'.")
                      .c_str());
            if (self.has_tensor_type())
              return nb::str("tensor_type");
            if (self.has_sequence_type())
              return nb::str("sequence_type");
            if (self.has_map_type())
              return nb::str("map_type");
            if (self.has_sparse_tensor_type())
              return nb::str("sparse_tensor_type");
            if (self.has_optional_type())
              return nb::str("optional_type");
            if (self.has_struct_type())
              return nb::str("struct_type");
            if (self.has_view_type())
              return nb::str("view_type");
            if (self.has_chart_type())
              return nb::str("chart_type");
            return nb::none();
          },
          nb::arg("oneof_name"),
          "Returns the name of the field set in the oneof ``oneof_name``, or None if no field is "
          "set, following the protobuf API.");
  PYADD_PROTO_SERIALIZATION(TypeProto);
  nb_TypeProto
      .def(
          "HasField",
          [](const TypeProto &self, const std::string &field_name) -> bool {
            if (field_name == "tensor_type")
              return self.has_tensor_type();
            if (field_name == "sequence_type")
              return self.has_sequence_type();
            if (field_name == "map_type")
              return self.has_map_type();
            if (field_name == "sparse_tensor_type")
              return self.has_sparse_tensor_type();
            if (field_name == "optional_type")
              return self.has_optional_type();
            if (field_name == "struct_type")
              return self.has_struct_type();
            if (field_name == "view_type")
              return self.has_view_type();
            if (field_name == "chart_type")
              return self.has_chart_type();
            if (field_name == "denotation")
              return self.has_denotation();
            throw nb::attribute_error(
                ("Protocol message has no field named '" + field_name + "'").c_str());
          },
          nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.")
      .def("__repr__", [](TypeProto &self) { return proto_repr_with_short_line(self); });
  DECLARE_REPEATED_FIELD_PROTO(TypeProto, rep_typeproto);
  define_repeated_field_type_proto(rep_typeproto, rep_typeproto_proto);

  PYDEFINE_PROTO_WITH_SUBTYPES(m, StructTypeProto);
  PYDEFINE_SUBPROTO(nb_StructTypeProto, StructTypeProto, Structure);
  using StructStructure = StructTypeProto::Structure;
  PYDEFINE_SUBPROTO(nb_sub_StructTypeProtoStructure, StructStructure, Field)
      .PYFIELD_STR(StructStructure::Field, name)
      .PYFIELD_STR(StructStructure::Field, doc_string)
      .PYFIELD_OPTIONAL_PROTO(StructStructure::Field, type)
      .PYFIELD_OPTIONAL_PROTO(StructStructure::Field, constant)
      .def("has_content", &StructStructure::Field::has_content)
      .def(
          "WhichOneof",
          [](const StructStructure::Field &self, const std::string &name) -> nb::object {
            if (name != "content")
              throw nb::value_error("Field has no such oneof.");
            if (self.has_type())
              return nb::str("type");
            if (self.has_constant())
              return nb::str("constant");
            return nb::none();
          },
          nb::arg("oneof_name"));
  PYADD_SUBPROTO_SERIALIZATION(StructStructure, Field);
  DECLARE_REPEATED_FIELD_SUBPROTO(StructStructure, Field, rep_struct_field);
  define_repeated_field_type_proto(rep_struct_field, rep_struct_field_proto);
  nb_sub_StructTypeProtoStructure.PYFIELD(StructTypeProto::Structure, field);
  PYADD_SUBPROTO_SERIALIZATION(StructTypeProto, Structure);

  PYDEFINE_SUBPROTO(nb_StructTypeProto, StructTypeProto, BitPacking);
  using StructBitPacking = StructTypeProto::BitPacking;
  PYDEFINE_SUBPROTO(nb_sub_StructTypeProtoBitPacking, StructBitPacking, Component)
      .PYFIELD_STR(StructBitPacking::Component, name)
      .PYFIELD(StructBitPacking::Component, bit_width);
  PYADD_SUBPROTO_SERIALIZATION(StructBitPacking, Component);
  DECLARE_REPEATED_FIELD_SUBPROTO(StructBitPacking, Component, rep_struct_component);
  define_repeated_field_type_proto(rep_struct_component, rep_struct_component_proto);
  nb_sub_StructTypeProtoBitPacking.PYFIELD(StructTypeProto::BitPacking, component)
      .PYFIELD(StructTypeProto::BitPacking, dimension);
  PYADD_SUBPROTO_SERIALIZATION(StructTypeProto, BitPacking);

  PYDEFINE_SUBPROTO(nb_StructTypeProto, StructTypeProto, Array)
      .PYFIELD_OPTIONAL_PROTO(StructTypeProto::Array, element_type)
      .PYFIELD(StructTypeProto::Array, dimension);
  PYADD_SUBPROTO_SERIALIZATION(StructTypeProto, Array);
  nb_StructTypeProto.PYFIELD_OPTIONAL_PROTO(StructTypeProto, array)
      .PYFIELD_OPTIONAL_PROTO(StructTypeProto, structure)
      .PYFIELD_OPTIONAL_PROTO(StructTypeProto, bit_packing)
      .PYFIELD_OPTIONAL_INT(StructTypeProto, type_ref)
      .PYFIELD_OPTIONAL_PROTO(StructTypeProto, decoder)
      .PYFIELD_OPTIONAL_PROTO(StructTypeProto, encoder)
      .PYFIELD_STR(StructTypeProto, name)
      .PYFIELD_STR(StructTypeProto, doc_string)
      .PYFIELD(StructTypeProto, metadata_props)
      .PYFIELD_OPTIONAL_INT(StructTypeProto, type_id)
      .def("has_kind", &StructTypeProto::has_kind)
      .def(
          "WhichOneof",
          [](const StructTypeProto &self, const std::string &name) -> nb::object {
            if (name != "kind")
              throw nb::value_error("StructTypeProto has no such oneof.");
            if (self.has_array())
              return nb::str("array");
            if (self.has_structure())
              return nb::str("structure");
            if (self.has_bit_packing())
              return nb::str("bit_packing");
            if (self.has_type_ref())
              return nb::str("type_ref");
            return nb::none();
          },
          nb::arg("oneof_name"));
  PYADD_PROTO_SERIALIZATION(StructTypeProto);
  DECLARE_REPEATED_FIELD_PROTO(StructTypeProto, rep_struct_type);
  define_repeated_field_type_proto(rep_struct_type, rep_struct_type_proto);

  PYDEFINE_PROTO(m, AffineLayoutProto)
      .def_prop_rw(
          "storage_type", [](const AffineLayoutProto &self) { return self.storage_type(); },
          [](AffineLayoutProto &self, nb::object value) {
            self.set_storage_type(nb::isinstance<nb::int_>(value)
                                      ? static_cast<TensorProto::DataType>(nb::cast<int>(value))
                                      : nb::cast<TensorProto::DataType>(value));
          },
          AffineLayoutProto::DOC_storage_type)
      .def("has_storage_type", &AffineLayoutProto::has_storage_type)
      .PYFIELD_OPTIONAL_PROTO(AffineLayoutProto, scale)
      .PYFIELD_OPTIONAL_PROTO(AffineLayoutProto, zero_point)
      .PYFIELD_OPTIONAL_INT(AffineLayoutProto, axis)
      .PYFIELD_OPTIONAL_INT(AffineLayoutProto, block_size)
      .PYFIELD_OPTIONAL_INT(AffineLayoutProto, signed_storage);
  PYADD_PROTO_SERIALIZATION(AffineLayoutProto);

  PYDEFINE_PROTO(m, EncodedValueProto)
      .PYFIELD_OPTIONAL_PROTO(EncodedValueProto, affine)
      .PYFIELD_OPTIONAL_PROTO(EncodedValueProto, struct_type)
      .PYFIELD_OPTIONAL_PROTO(EncodedValueProto, logical_type)
      .def_prop_rw(
          "raw_data",
          [](const EncodedValueProto &self) {
            return nb::bytes(reinterpret_cast<const char *>(self.raw_data_.data()),
                             self.raw_data_.size());
          },
          [](EncodedValueProto &self, nb::bytes data) {
            self.set_raw_data(data.data(), data.size());
          },
          EncodedValueProto::DOC_raw_data)
      .def("has_raw_data", &EncodedValueProto::has_raw_data)
      .PYFIELD(EncodedValueProto, external_data)
      .def_prop_rw(
          "data_location", [](const EncodedValueProto &self) { return self.data_location(); },
          [](EncodedValueProto &self, nb::object value) {
            self.set_data_location(
                nb::isinstance<nb::int_>(value)
                    ? static_cast<TensorProto::DataLocation>(nb::cast<int>(value))
                    : nb::cast<TensorProto::DataLocation>(value));
          },
          EncodedValueProto::DOC_data_location)
      .def("has_data_location", &EncodedValueProto::has_data_location)
      .PYFIELD_STR(EncodedValueProto, name)
      .PYFIELD_STR(EncodedValueProto, doc_string)
      .PYFIELD_STR(EncodedValueProto, parameter_ref)
      .def("has_layout", &EncodedValueProto::has_layout)
      .def(
          "WhichOneof",
          [](const EncodedValueProto &self, const std::string &name) -> nb::object {
            if (name != "layout")
              throw nb::value_error("EncodedValueProto has no such oneof.");
            if (self.has_affine())
              return nb::str("affine");
            if (self.has_struct_type())
              return nb::str("struct_type");
            return nb::none();
          },
          nb::arg("oneof_name"));
  PYADD_PROTO_SERIALIZATION(EncodedValueProto);
  DECLARE_REPEATED_FIELD_PROTO(EncodedValueProto, rep_encoded_value);
  define_repeated_field_type_proto(rep_encoded_value, rep_encoded_value_proto);

  PYDEFINE_PROTO(m, PagedCacheBlockProto)
      .PYFIELD_OPTIONAL_INT(PagedCacheBlockProto, start)
      .PYFIELD_OPTIONAL_INT(PagedCacheBlockProto, length)
      .PYFIELD_OPTIONAL_PROTO(PagedCacheBlockProto, key)
      .PYFIELD_OPTIONAL_PROTO(PagedCacheBlockProto, encoded_key)
      .PYFIELD_OPTIONAL_PROTO(PagedCacheBlockProto, value)
      .PYFIELD_OPTIONAL_PROTO(PagedCacheBlockProto, encoded_value)
      .def("WhichOneof",
           [](const PagedCacheBlockProto &self, const std::string &name) -> nb::object {
             if (name == "key_payload") {
               if (self.has_key())
                 return nb::str("key");
               if (self.has_encoded_key())
                 return nb::str("encoded_key");
             } else if (name == "value_payload") {
               if (self.has_value())
                 return nb::str("value");
               if (self.has_encoded_value())
                 return nb::str("encoded_value");
             } else
               throw nb::value_error("PagedCacheBlockProto has no such oneof.");
             return nb::none();
           });
  PYADD_PROTO_SERIALIZATION(PagedCacheBlockProto);
  DECLARE_REPEATED_FIELD_PROTO(PagedCacheBlockProto, rep_paged_block);
  define_repeated_field_type_proto(rep_paged_block, rep_paged_block_proto);
  PYDEFINE_PROTO(m, PagedCacheProto)
      .PYFIELD(PagedCacheProto, blocks)
      .PYFIELD_STR(PagedCacheProto, name)
      .PYFIELD_STR(PagedCacheProto, doc_string);
  PYADD_PROTO_SERIALIZATION(PagedCacheProto);
  DECLARE_REPEATED_FIELD_PROTO(PagedCacheProto, rep_paged_cache);
  define_repeated_field_type_proto(rep_paged_cache, rep_paged_cache_proto);

  PYDEFINE_PROTO(m, ViewBlockProto)
      .PYFIELD_REPEATED_STR(ViewBlockProto, column_names)
      .PYFIELD_OPTIONAL_PROTO(ViewBlockProto, type)
      .PYFIELD_STR(ViewBlockProto, initializer)
      .PYFIELD_OPTIONAL_PROTO(ViewBlockProto, tensor)
      .PYFIELD_OPTIONAL_PROTO(ViewBlockProto, encoded_value)
      .PYFIELD_STR(ViewBlockProto, doc_string)
      .PYFIELD_OPTIONAL_PROTO(ViewBlockProto, validity)
      .PYFIELD_OPTIONAL_PROTO(ViewBlockProto, dictionary)
      .def(
          "WhichOneof",
          [](const ViewBlockProto &self, const std::string &name) -> nb::object {
            if (name != "data")
              throw nb::value_error("ViewBlockProto has no such oneof.");
            if (self.has_initializer())
              return nb::str("initializer");
            if (self.has_tensor())
              return nb::str("tensor");
            if (self.has_encoded_value())
              return nb::str("encoded_value");
            return nb::none();
          },
          nb::arg("oneof_name"));
  PYADD_PROTO_SERIALIZATION(ViewBlockProto);
  DECLARE_REPEATED_FIELD_PROTO(ViewBlockProto, rep_view_block);
  define_repeated_field_type_proto(rep_view_block, rep_view_block_proto);
  PYDEFINE_PROTO(m, ViewProto)
      .PYFIELD_STR(ViewProto, name)
      .PYFIELD_OPTIONAL_INT(ViewProto, num_rows)
      .PYFIELD(ViewProto, blocks)
      .PYFIELD_STR(ViewProto, doc_string)
      .PYFIELD_REPEATED_STR(ViewProto, column_order)
      .PYFIELD(ViewProto, metadata_props)
      .PYFIELD_REPEATED_STR(ViewProto, index_columns)
      .PYFIELD_OPTIONAL_PROTO(ViewProto, column_index);
  PYADD_PROTO_SERIALIZATION(ViewProto);
  DECLARE_REPEATED_FIELD_PROTO(ViewProto, rep_view);
  define_repeated_field_type_proto(rep_view, rep_view_proto);
  PYDEFINE_PROTO(m, ChartProto)
      .PYFIELD_STR(ChartProto, name)
      .PYFIELD_OPTIONAL_PROTO(ChartProto, view)
      .PYFIELD_STR(ChartProto, type)
      .PYFIELD(ChartProto, metadata_props)
      .PYFIELD_STR(ChartProto, doc_string);
  PYADD_PROTO_SERIALIZATION(ChartProto);
  DECLARE_REPEATED_FIELD_PROTO(ChartProto, rep_chart);
  define_repeated_field_type_proto(rep_chart, rep_chart_proto);
  PYDEFINE_PROTO(m, ViewTypeProto)
      .PYFIELD_OPTIONAL_PROTO(ViewTypeProto, num_rows)
      .PYFIELD(ViewTypeProto, blocks)
      .PYFIELD_REPEATED_STR(ViewTypeProto, column_order);
  PYADD_PROTO_SERIALIZATION(ViewTypeProto);
  PYDEFINE_PROTO(m, ChartTypeProto)
      .PYFIELD_STR(ChartTypeProto, type)
      .PYFIELD_OPTIONAL_PROTO(ChartTypeProto, view);
  PYADD_PROTO_SERIALIZATION(ChartTypeProto);

  PYDEFINE_PROTO(m, ExtendedInitializerProto)
      .PYFIELD_OPTIONAL_PROTO(ExtendedInitializerProto, encoded_value)
      .PYFIELD_OPTIONAL_PROTO(ExtendedInitializerProto, paged_cache)
      .PYFIELD_OPTIONAL_PROTO(ExtendedInitializerProto, view)
      .PYFIELD_OPTIONAL_PROTO(ExtendedInitializerProto, chart)
      .def(
          "WhichOneof",
          [](const ExtendedInitializerProto &self, const std::string &name) -> nb::object {
            if (name != "value")
              throw nb::value_error("ExtendedInitializerProto has no such oneof.");
            if (self.has_encoded_value())
              return nb::str("encoded_value");
            if (self.has_paged_cache())
              return nb::str("paged_cache");
            if (self.has_view())
              return nb::str("view");
            if (self.has_chart())
              return nb::str("chart");
            return nb::none();
          },
          nb::arg("oneof_name"));
  PYADD_PROTO_SERIALIZATION(ExtendedInitializerProto);
  DECLARE_REPEATED_FIELD_PROTO(ExtendedInitializerProto, rep_extended_initializer);
  define_repeated_field_type_proto(rep_extended_initializer, rep_extended_initializer_proto);

  auto bind_structured_presence = [](auto &cls) {
    cls.def(
        "HasField",
        [](nb::object self, const std::string &name) {
          std::string method = "has_" + name;
          if (!nb::hasattr(self, method.c_str()))
            throw nb::attribute_error(
                ("Protocol message has no field named '" + name + "'").c_str());
          return nb::cast<bool>(self.attr(method.c_str())());
        },
        nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.");
  };
  bind_structured_presence(nb_StructTypeProto);
  bind_structured_presence(nb_sub_StructTypeProtoStructure);
  bind_structured_presence(nb_sub_StructStructureField);
  bind_structured_presence(nb_sub_StructTypeProtoBitPacking);
  bind_structured_presence(nb_sub_StructBitPackingComponent);
  bind_structured_presence(nb_sub_StructTypeProtoArray);
  bind_structured_presence(nb_AffineLayoutProto);
  bind_structured_presence(nb_EncodedValueProto);
  bind_structured_presence(nb_PagedCacheBlockProto);
  bind_structured_presence(nb_PagedCacheProto);
  bind_structured_presence(nb_ViewBlockProto);
  bind_structured_presence(nb_ViewProto);
  bind_structured_presence(nb_ChartProto);
  bind_structured_presence(nb_ViewTypeProto);
  bind_structured_presence(nb_ChartTypeProto);
  bind_structured_presence(nb_ExtendedInitializerProto);
}

} // namespace onnxpy_proto_internal
