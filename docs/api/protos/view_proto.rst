=========
ViewProto
=========

A table whose columns are grouped by type into blocks. A view is stored in a
graph through the ``ExtendedInitializerProto.view`` alternative, or used alone.

Every ``ViewBlockProto`` names its columns and holds one matrix of shape
``[number of columns, number of rows]``: each row of the matrix is one column of
the table. The data is one of:

* ``initializer``: the name of a dense or encoded initializer of the same graph,
* ``tensor``: an embedded :doc:`tensor_proto`,
* ``encoded_value``: an embedded :doc:`encoded_value_proto`,
* nothing: the block only declares a schema.

.. code-block:: python

    import numpy
    import onnx_light.onnx.helper as oh
    import onnx_light.onnx.numpy_helper as onh
    from onnx_light import onnx
    from onnx_light.onnx_proto import verify

    view = onnx.ViewProto()
    view.name = "prices"
    block = view.blocks.add()
    block.column_names = ["open", "close"]
    block.type.CopyFrom(oh.make_tensor_type_proto(onnx.TensorProto.FLOAT, None))
    block.tensor.CopyFrom(
        onh.from_array(numpy.array([[1, 2, 3], [2, 3, 4]], dtype=numpy.float32))
    )
    verify.verify_view(view)

Types and missing values
========================

``type`` is the logical type of the elements, a ``tensor_type`` or a
``struct_type``; there is no type for arbitrary objects. Dates use the
``TIMESTAMP`` and ``DURATION`` element types.

``validity`` is an optional ``BOOL`` or ``UINT8`` mask with the shape of the
data, where 0 marks a missing value. A categorical block declares the type
``STRING`` and a 1-D ``STRING`` tensor ``dictionary``: its data then holds
``INT32`` codes, and -1 marks a missing value. The codes must be dense: encoded
data is rejected because the range of its codes cannot be checked.

Order and indices
=================

``column_order`` is the display order, a permutation of all column names; the
block order applies when it is empty. ``index_columns`` names the columns
indexing the rows.

``column_index`` describes column labels with several levels, such as the result
of a pivot. It is a view with one row per data column, index columns excluded,
and one column per level. The name of an unnamed level is empty.

``metadata_props`` is free. Keys written by data-cube start with ``data_cube.``.

Validation and graph transformations
====================================

:func:`onnx_light.onnx_proto.verify.verify_view` validates a view alone, or
within a model when one is given. ``check_model`` and ``verify_model`` validate
every view of a graph. External data is checked as metadata, without reading it.

A view is not a runtime value: it has no shape, and no operator reads it. The
runtime ignores it. ``GraphBuilder`` always keeps views and the initializers they
refer to, even when no node uses them. A rewriting removing such an initializer
is rejected.

.. autoclass:: onnx_light.onnx.ViewProto
    :members:

.. autoclass:: onnx_light.onnx.ViewBlockProto
    :members:
