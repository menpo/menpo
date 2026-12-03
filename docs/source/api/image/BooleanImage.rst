.. _menpo-image-BooleanImage:

.. currentmodule:: menpo.image

BooleanImage (deprecated)
=========================
A mask is an :map:`Image` of one channel of ``bool`` pixels, and :map:`Image`
has the mask methods. ``BooleanImage`` and its constructors keep working, with a
deprecation warning, and give an :map:`Image`.

.. autoclass:: BooleanImage
  :members: init_blank, init_from_pointcloud, init_from_channels_at_back

.. autofunction:: menpo.image.boolean.mask_from_array
