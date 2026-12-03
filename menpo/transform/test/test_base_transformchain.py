from unittest.mock import Mock

from menpo.transform import Transform, TransformChain


def test_transformchain_apply():
    mocked_transform = Mock()
    mocked_transform._apply.return_value = 3
    mocked_transform2 = Mock()
    mocked_transform2._apply.return_value = 4
    transforms = [mocked_transform, mocked_transform2]
    tr = TransformChain(transforms)  # ty: ignore[invalid-argument-type]  # mocks stand in for transforms
    result = tr.apply(1)  # ty: ignore[no-matching-overload]  # mocks stand in for transforms
    assert result == 4


def test_transformchain_composes_inplace_with():
    tr = TransformChain([])
    assert tr.composes_inplace_with == Transform


def test_transformchain_compose_before_composes_with():
    tr = TransformChain([])
    new_tr = tr.compose_before(Mock(spec=Transform))
    assert isinstance(new_tr, TransformChain)
    assert new_tr is not tr
    assert len(new_tr.transforms) == 1


def test_transformchain_compose_before_inplace_order():
    m1 = Mock(spec=Transform)
    m2 = Mock(spec=Transform)
    tr = TransformChain([m1])
    tr.compose_before_inplace(m2)
    assert tr.transforms[1] is m2


def test_transformchain_compose_after_inplace_order():
    m1 = Mock(spec=Transform)
    m2 = Mock(spec=Transform)
    tr = TransformChain([m1])
    tr.compose_after_inplace(m2)
    assert tr.transforms[0] is m2


def test_transformchain_compose_before_inplace_composes_with():
    tr = TransformChain([])
    ref = tr
    no_return = tr.compose_after_inplace(Mock(spec=Transform))
    assert no_return is None
    assert ref is tr
    assert len(tr.transforms) == 1


def test_transformchain_compose_after_composes_with():
    tr = TransformChain([])
    new_tr = tr.compose_after(Mock(spec=Transform))
    assert isinstance(new_tr, TransformChain)
    assert new_tr is not tr
    assert len(new_tr.transforms) == 1


def test_transformchain_compose_after_inplace_composes_with():
    tr = TransformChain([])
    ref = tr
    no_return = tr.compose_after_inplace(Mock(spec=Transform))
    assert no_return is None
    assert ref is tr
    assert len(tr.transforms) == 1
