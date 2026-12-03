from __future__ import annotations

import collections.abc as collections_abc
import importlib.util
import os
import textwrap
import warnings
from collections.abc import Callable, Iterable, Mapping
from functools import partial, wraps
from itertools import chain
from pathlib import Path, PurePath
from typing import (
    TYPE_CHECKING,
    Any,
    Concatenate,
    Generic,
    ParamSpec,
    Self,
    SupportsIndex,
    TypeVar,
    cast,
    overload,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from menpo.landmark.base import Landmarkable
    from menpo.shape import PointCloud

T = TypeVar("T")
U = TypeVar("U")
R = TypeVar("R")
P = ParamSpec("P")
F = TypeVar("F", bound=Callable[..., Any])


def _pairs(
    x: Mapping[str, Any] | Iterable[tuple[str, Any]] | None,
) -> list[tuple[str, Any]]:
    if x is None:
        return []
    if isinstance(x, Mapping):
        return list(cast("Mapping[str, Any]", x).items())
    return list(x)


def describe(
    obj: object,
    fields: Mapping[str, Any] | Iterable[tuple[str, Any]] | None = None,
    details: Mapping[str, Any] | Iterable[tuple[str, Any]] | None = None,
) -> str:
    r"""
    Build the text of ``str(obj)`` for a Menpo object, in the form that every
    Menpo object uses. (``repr`` is the same text, so that evaluating an object
    in a notebook shows it: see issue #752.)

    The text is:

    1. A **summary line**: ``ClassName: key: value, key: value``. It starts
       with the name of the class of `obj` (so subclasses are named right), the
       keys are the names of attributes a user can read (``n_points``,
       ``n_dims``, ``shape``, ``n_channels``...) and the values are short. With
       no `fields` the line is just ``ClassName``. It is not a sentence: no
       trailing full stop and no trailing space.
    2. Optionally **details**, one ``key: value`` per line, indented by two
       spaces. A value of several lines (a matrix, a decomposition) goes on the
       lines after its key, indented by four.

    Never put the state of the object, or a large array, in the text.

    Parameters
    ----------
    obj : `object`
        The object that is being described.
    fields : `dict` or `list` of `(str, object)`, optional
        What goes in the summary line, in order.
    details : `dict` or `list` of `(str, object)`, optional
        What goes on the lines after it, in order.

    Returns
    -------
    text : `str`
        The text, with no trailing new line.
    """
    fields = _pairs(fields)
    details = _pairs(details)
    text = type(obj).__name__
    if fields:
        text += ": " + ", ".join("{}: {}".format(k, v) for k, v in fields)
    for key, value in details:
        lines = str(value).split("\n")
        if len(lines) == 1:
            text += "\n  {}: {}".format(key, lines[0])
        else:
            text += "\n  {}:".format(key)
            text += "".join("\n    " + line.rstrip() for line in lines)
    return text


class Copyable(object):
    """
    Efficient copying of classes containing numpy arrays.

    Interface that provides a single method for copying classes very
    efficiently.
    """

    def copy(self) -> Self:
        r"""
        Generate an efficient copy of this object.

        Note that Numpy arrays and other :map:`Copyable` objects on ``self``
        will be deeply copied. Dictionaries and sets will be shallow copied,
        and everything else will be assigned (no copy will be made).

        Classes that store state other than numpy arrays and immutable types
        should overwrite this method to ensure all state is copied.

        Returns
        -------
        ``type(self)``
            A copy of this object
        """
        new = self.__class__.__new__(self.__class__)
        for k, v in self.__dict__.items():
            if isinstance(v, PurePath):
                # paths are immutable (and Python 3.14 gave Path a ``copy(target)``
                # method that copies files on disk, which is not what we want here)
                new.__dict__[k] = v
                continue
            try:
                new.__dict__[k] = v.copy()
            except AttributeError:
                new.__dict__[k] = v
        return new

    def __str__(self) -> str:
        # We have to be sure that we implement __str__ otherwise the __repr__
        # implementation below will lead to an infinite recursion. Classes that
        # have something to say override this with describe(); the default is
        # just the name of the class (it used to dump __dict__, which for a
        # model is pages of arrays).
        return describe(self)

    def __repr__(self) -> str:
        # Most classes in Menpo derive from Copyable, so it's a handy place
        # to implement Menpo-wide behavior. For use in the notebook, we find
        # __repr__ representations not of very much use, so we default to
        # showing the string representation for this case. See
        # https://github.com/menpo/menpo/issues/752 for discussion.
        return self.__str__()


class Vectorizable(Copyable):
    """
    Flattening of rich objects to vectors and rebuilding them back.

    Interface that provides methods for 'flattening' an object into a
    vector, and restoring from the same vectorized form. Useful for
    statistical analysis of objects, which commonly requires the data
    to be provided as a single vector.
    """

    @property
    def n_parameters(self) -> int:
        r"""The length of the vector that this object produces.

        :type: `int`
        """
        return (self.as_vector()).shape[0]

    def as_vector(self, **kwargs: Any) -> NDArray[Any]:
        """
        Returns a flattened representation of the object as a single
        vector.

        Returns
        -------
        vector : (N,) ndarray
            The core representation of the object, flattened into a
            single vector. Note that this is always a view back on to the
            original object, but is not writable.
        """
        v = self._as_vector(**kwargs)
        v.flags.writeable = False
        return v

    def _as_vector(self, *args: Any, **kwargs: Any) -> NDArray[Any]:
        """
        Returns a flattened representation of the object as a single
        vector.

        Returns
        -------
        vector : ``(n_parameters,)`` `ndarray`
            The core representation of the object, flattened into a
            single vector.
        """
        raise NotImplementedError()

    def from_vector_inplace(self, vector: NDArray[Any]) -> None:
        """
        Deprecated. Use the non-mutating API, :map:`from_vector`.

        For internal usage in performance-sensitive spots,
        see `_from_vector_inplace()`

        Parameters
        ----------
        vector : ``(n_parameters,)`` `ndarray`
            Flattened representation of this object
        """
        warnings.warn(
            "the public API for inplace operations is deprecated "
            "and will be removed in a future version of Menpo. "
            "Use .from_vector() instead.",
            MenpoDeprecationWarning,
        )
        self._from_vector_inplace(vector)

    def _from_vector_inplace(self, vector: NDArray[Any]) -> None:
        """
        Update the state of this object from a vector form.

        Parameters
        ----------
        vector : ``(n_parameters,)`` `ndarray`
            Flattened representation of this object
        """
        raise NotImplementedError()

    def from_vector(self, vector: NDArray[Any]) -> Self:
        """
        Build a new instance of the object from it's vectorized state.

        ``self`` is used to fill out the missing state required to
        rebuild a full object from it's standardized flattened state. This
        is the default implementation, which is which is a ``deepcopy`` of the
        object followed by a call to :meth:`from_vector_inplace()`. This method
        can be overridden for a performance benefit if desired.

        Parameters
        ----------
        vector : ``(n_parameters,)`` `ndarray`
            Flattened representation of the object.

        Returns
        -------
        object : ``type(self)``
            An new instance of this class.
        """
        new = self.copy()
        new._from_vector_inplace(vector)
        return new

    def has_nan_values(self) -> bool:
        """
        Tests if the vectorized form of the object contains ``nan`` values or
        not. This is particularly useful for objects with unknown values that
        have been mapped to ``nan`` values.

        Returns
        -------
        has_nan_values : `bool`
            If the vectorized object contains ``nan`` values.
        """
        import numpy as np

        return bool(np.any(np.isnan(self.as_vector())))


class Targetable(Copyable):
    """Interface for objects that can produce a target :map:`PointCloud`.

    This could for instance be the result of an alignment or a generation of a
    :map:`PointCloud` instance from a shape model.

    Implementations must define sensible behavior for:

     - what a target is: see :attr:`target`
     - how to set a target: see :meth:`set_target`
     - how to update the object after a target is set:
       see :meth:`_sync_state_from_target`
     - how to produce a new target after the changes:
       see :meth:`_new_target_from_state`

    Note that :meth:`_sync_target_from_state` needs to be triggered as
    appropriate by subclasses e.g. when :map:`from_vector_inplace` is
    called. This will in turn trigger :meth:`_new_target_from_state`, which each
    subclass must implement.
    """

    @property
    def n_dims(self) -> int:
        r"""The number of dimensions of the :attr:`target`.

        :type: `int`
        """
        return self.target.n_dims

    @property
    def n_points(self) -> int:
        r"""The number of points on the :attr:`target`.

        :type: `int`
        """
        return self.target.n_points

    @property
    def target(self) -> PointCloud:
        r"""The current :map:`PointCloud` that this object produces.

        :type: :map:`PointCloud`
        """
        raise NotImplementedError()

    def set_target(self, new_target: PointCloud) -> None:
        r"""
        Update this object so that it attempts to recreate the ``new_target``.

        Parameters
        ----------
        new_target : :map:`PointCloud`
            The new target that this object should try and regenerate.
        """
        self._target_setter_with_verification(new_target)  # trigger the update
        self._sync_state_from_target()  # and a sync

    def _target_setter_with_verification(self, new_target: PointCloud) -> None:
        r"""Updates the target, checking it is sensible, without triggering a
        sync.

        Should be called by :meth:`_sync_target_from_state` once it has
        generated a suitable target representation.

        Parameters
        ----------
        new_target : :map:`PointCloud`
            The new target that should be set.
        """
        self._verify_target(new_target)
        self._target_setter(new_target)

    def _verify_target(self, new_target: PointCloud) -> None:
        r"""Performs sanity checks to ensure that the new target is valid.

        This includes checking the dimensionality matches and the number of
        points matches the current target's values.

        Parameters
        ----------
        new_target : :map:`PointCloud`
            The target that needs to be verified.

        Raises
        ------
        ValueError
            If the ``new_target`` has differing ``n_points`` or ``n_dims`` to
            ``self``.
        """
        # If the target is None (i.e. on construction) then dodge the
        # verification
        if self.target is None:
            return
        if new_target.n_dims != self.target.n_dims:
            raise ValueError(
                "The current target is {}D, the new target is {}D - new "
                "target has to have the same dimensionality as the "
                "old".format(self.target.n_dims, new_target.n_dims)
            )
        elif new_target.n_points != self.target.n_points:
            raise ValueError(
                "The current target has {} points, the new target has {} "
                "- new target has to have the same number of points as the"
                " old".format(self.target.n_points, new_target.n_points)
            )

    def _target_setter(self, new_target: PointCloud) -> None:
        r"""Sets the target to the new value.

        Does no synchronization. Note that it is advisable that
        :meth:`_target_setter_with_verification` is called from
        subclasses instead of this.

        Parameters
        ----------
        new_target : :map:`PointCloud`
            The new target that will be set.
        """
        raise NotImplementedError()

    def _sync_target_from_state(self) -> None:
        new_target = self._new_target_from_state()
        self._target_setter_with_verification(new_target)

    def _new_target_from_state(self) -> PointCloud:
        r"""Generate a new target that is correct after changes to the object.

        Returns
        -------
        object : ``type(self)``
        """
        raise NotImplementedError()

    def _sync_state_from_target(self) -> None:
        r"""Synchronizes the object state to be correct after changes to the
        target.

        Called automatically from the target setter. This is called after the
        target is updated - only handle synchronization here.
        """
        raise NotImplementedError()


def menpo_src_dir_path() -> Path:
    r"""The path to the top of the menpo Python package.

    Useful for locating where the data folder is stored.

    Returns
    -------
    path : ``pathlib.Path``
        The full path to the top of the Menpo package
    """
    from pathlib import Path  # to avoid cluttering the menpo.base namespace

    return Path(os.path.abspath(__file__)).parent


class MenpoDeprecationWarning(Warning):
    r"""
    A warning that functionality in Menpo will be deprecated in a future major
    release.
    """

    pass


class MenpoMissingDependencyError(ImportError):
    r"""
    An exception that a dependency required for the requested functionality
    could not be imported.

    Raise it from an ``except ImportError as e`` block with the error itself,
    ``raise MenpoMissingDependencyError(e)``, so that the message is about what
    really went wrong:

    - if a package is not installed (a ``ModuleNotFoundError`` for a package
      that cannot be found), the message says to install that package;
    - for any other import failure (a missing system library, a module that is
      missing from a package that is installed, a name that a package that is
      too old does not have), it does not invent a package to install, and shows
      the error;
    - either way, the original error is in the message.

    It can also be raised with the name of a package, which is then the one that
    the message says to install.

    Parameters
    ----------
    package_name : `str` or `ImportError`
        The name of the package that is missing, or the error that was raised
        when importing it.

    Attributes
    ----------
    missing_name : `str` or ``None``
        The package that is not installed, or ``None`` if the error is not
        that a package is missing.
    """

    def __init__(self, package_name: str | ImportError | None) -> None:
        super(MenpoMissingDependencyError, self).__init__()
        original = None
        if isinstance(package_name, ImportError):
            original, package_name = package_name, self._missing_package(package_name)
        self.missing_name = package_name
        self.message = self._make_message(package_name, original)

    @staticmethod
    def _missing_package(error: ImportError) -> str | None:
        # The name of the package that is not installed, or None if this is
        # not a package that is missing.
        name = getattr(error, "name", None)
        if not isinstance(error, ModuleNotFoundError) or not name:
            return None
        # a missing submodule is reported with its dotted name ("pkg.sub"); the
        # package is what would be installed
        package = name.split(".")[0]
        try:
            importable = importlib.util.find_spec(package) is not None
        except (ImportError, ValueError, AttributeError):
            importable = False
        # "pkg" is installed and lacks "pkg.sub": there is nothing to install
        return None if importable else package

    @staticmethod
    def _make_message(package_name: str | None, original: ImportError | None) -> str:
        if package_name is not None:
            message = textwrap.dedent(
                """
                You need to install the '{pname}' package in order to use this
                functionality. Try the command

                    pip install {pname}

                in your terminal. Note that some packages (e.g. scikit-image) have
                a different name on PyPI than the one that is imported (skimage), in
                which case that command will not find them.
                """
            ).format(pname=package_name)
        else:
            message = textwrap.dedent(
                """
                A package that is needed for this functionality could not be
                imported. This is not a package that is simply missing: it may be a
                system library that it needs, or a version of a package that is too
                old, so read the error below.
                """
            )
        if original is not None:
            message += "\nThe import failed with:\n\n    {}: {}\n".format(
                type(original).__name__, original
            )
        return message

    def __str__(self) -> str:
        return self.message


def name_of_callable(c: object) -> str:
    r"""
    Return the name of a callable (function or callable class) as a string.
    Recurses on partial function to attempt to find the wrapped
    methods actual name.

    Parameters
    ----------
    c : `callable`
        A callable class or function, or any valid Python object that can
        be wrapped with partial.

    Returns
    -------
    name : `str`
        The name of the passed object.
    """
    try:
        if isinstance(c, partial):  # partial
            # Recursively call as partial may be wrapping either a callable
            # or a function (or another partial for some reason!)
            return name_of_callable(c.func)
        else:
            return str(getattr(c, "__name__"))  # function
    except AttributeError:
        return c.__class__.__name__  # callable class


class doc_inherit(object):
    """
    Docstring inheriting method descriptor.

    This uses some Python magic in order to create a decorator that implements
    the descriptor protocol that allows functions to inherit documentation.
    This is particularly useful for methods that directly override methods
    on their base class and simply alter the implementation but not the
    effective behaviour. Usage of this decorator is as follows:

        @doc_inherit()
        def foo():
            # Do something, but inherit the documentation from the method
            # called 'foo' found on the super() chain.

        @doc_inherit(name="foo2")
        def foo():
            # Do something, but inherit the documentation from the method
            # called 'foo2' found on the super() chain.

    When no argument is passed the name of the method being decorated is
    looked up on the ``super`` call chain.

    Parameters
    ----------
    name : `str`
        The name of the method to copy documentation from that exists somewhere
        on the ``super`` inheritance hierarchy.
    """

    def __init__(self, name: str | None = None) -> None:
        self.name = name

    def __call__(self, mthd: F) -> F:
        # Implementing the call method on a decorator allows the decorator
        # to recieve arguments in the constructor (__init__). Therefore,
        # the argument to the call method is always the method being wrapped.
        # If name is None then default to the name of the method being wrapped.
        # Type checkers see the method itself (the descriptor calls it with the
        # same arguments), so overrides are checked like those of any method.
        name = self.name or getattr(mthd, "__name__")
        return cast("F", _InheritedDoc(mthd, name))


class _InheritedDoc(Generic[P, R]):
    """The descriptor :class:`doc_inherit` returns: the wrapped method, with
    its signature, and the documentation of the method of the same name on the
    ``super`` chain."""

    def __init__(self, mthd: Callable[Concatenate[Any, P], R], name: str) -> None:
        self.mthd = mthd
        self.name = name

    @overload
    def __get__(self, obj: None, cls: type) -> Callable[Concatenate[Any, P], R]: ...
    @overload
    def __get__(self, obj: object, cls: type) -> Callable[P, R]: ...
    def __get__(
        self, obj: object | None, cls: type
    ) -> Callable[Concatenate[Any, P], R] | Callable[P, R]:
        # Implement the descriptor protocol. There are two different calling
        # strategies that involve whether the wrapped method has been passed
        # an instance or not.
        if obj is not None:
            return self._get_with_instance(obj, cls)
        else:
            return self._get_with_no_instance(cls)

    def _get_with_instance(self, obj: object, cls: type) -> Callable[P, R]:
        # An instance was passed, so lookup the name on the super chain
        overridden = getattr(super(cls, obj), self.name, None)  # ty: ignore[invalid-super-argument]  # ty can't check a class held in a variable

        # Return the wrapped method, passing through the arguments and the
        # object instance.
        @wraps(self.mthd, assigned=("__name__", "__module__"))
        def f(*args: P.args, **kwargs: P.kwargs) -> R:
            return self.mthd(obj, *args, **kwargs)

        return self._use_parent_doc(f, overridden)

    def _get_with_no_instance(self, cls: type) -> Callable[Concatenate[Any, P], R]:
        # This case is more complicated (than when an instance is passed). Here
        # we use reflection to try and lookup the method. When found, we drop
        # out the loop.
        overridden = None
        for parent in cls.__mro__[1:]:
            overridden = getattr(parent, self.name, None)
            if overridden:
                break

        # Return the wrapped method, passing through the arguments and the
        # object instance.
        @wraps(self.mthd, assigned=("__name__", "__module__"))
        def f(instance: Any, *args: P.args, **kwargs: P.kwargs) -> R:
            return self.mthd(instance, *args, **kwargs)

        return self._use_parent_doc(f, overridden)

    def _use_parent_doc(self, func: F, source: object | None) -> F:
        # Attach the documentation (unless the method was not found on the
        # super chain).
        if source is None:
            raise NameError("Can't find '{}' in parents".format(self.name))
        func.__doc__ = source.__doc__
        return func


class LazyList(collections_abc.Sequence[T], Copyable):
    r"""
    An immutable sequence that provides the ability to lazily access objects.
    In truth, this sequence simply wraps a list of callables which are then
    indexed and invoked. However, if the callable represents a function that
    lazily access memory, then this list simply implements a lazy list
    paradigm.

    When slicing, another `LazyList` is returned, containing the subset
    of callables.

    Parameters
    ----------
    callables : list of `callable`
        A list of `callable` objects that will be invoked if directly indexed.
    """

    def __init__(self, callables: Sequence[Callable[[], T]]) -> None:
        # a list is kept as it is (no copy); any other sequence becomes one
        self._callables: list[Callable[[], T]] = (
            callables if isinstance(callables, list) else list(callables)
        )

    @overload
    def __getitem__(self, slice_: SupportsIndex) -> T: ...
    @overload
    def __getitem__(self, slice_: slice | Iterable[Any]) -> LazyList[T]: ...
    def __getitem__(
        self, slice_: SupportsIndex | slice | Iterable[Any]
    ) -> T | LazyList[T]:
        # note that we have to check for iterable *before* __index__ as ndarray
        # has both (but we expect the iteration behavior when slicing)
        if isinstance(slice_, collections_abc.Iterable):
            # An iterable object is passed - return a new LazyList
            return LazyList([self._callables[s] for s in slice_])
        elif isinstance(slice_, slice):
            return LazyList(self._callables[slice_])
        else:
            # PEP 357 and single integer index access - returns element
            return self._callables[slice_.__index__()]()

    def __len__(self) -> int:
        return len(self._callables)

    @classmethod
    def init_from_iterable(
        cls, iterable: Iterable[Any], f: Callable[[Any], Any] | None = None
    ) -> LazyList[Any]:
        r"""
        Create a lazy list from an existing iterable (think Python `list`) and
        optionally a `callable` that expects a single parameter which will be
        applied to each element of the list. This allows for simply
        creating a `LazyList` from an existing list and if no `callable` is
        provided the identity function is assumed.

        Parameters
        ----------
        iterable : `collections.abc.Iterable`
            An iterable object such as a `list`.
        f : `callable`, optional
            Callable expecting a single parameter.

        Returns
        -------
        lazy : `LazyList`
            A LazyList where each element returns each item of the provided
            iterable, optionally with `f` applied to it.
        """

        def identity(i: Any) -> Any:
            return i

        return cls([partial(identity if f is None else f, x) for x in iterable])

    @classmethod
    def init_from_index_callable(
        cls, f: Callable[[int], U], n_elements: int
    ) -> LazyList[U]:
        r"""
        Create a lazy list from a `callable` that expects a single parameter,
        the index into an underlying sequence. This allows for simply
        creating a `LazyList` from a `callable` that likely wraps
        another list in a closure.

        Parameters
        ----------
        f : `callable`
            Callable expecting a single integer parameter, index. This is an
            index into (presumably) an underlying sequence.
        n_elements : `int`
            The number of elements in the underlying sequence.

        Returns
        -------
        lazy : `LazyList`
            A LazyList where each element returns the underlying indexable
            object wrapped by ``f``.
        """
        return cast("type[LazyList[U]]", cls)(
            [partial(f, i) for i in range(n_elements)]
        )

    def map(self, f: Callable[[T], U] | Iterable[Callable[[T], U]]) -> LazyList[U]:
        r"""
        Create a new LazyList where the passed callable ``f`` wraps
        each element.

        ``f`` should take a single parameter, ``x``, that is the result
        of the underlying callable -  it must also return a value. Note that
        mapping is lazy and thus calling this function should return
        immediately.

        Alternatively, ``f`` may be a list of `callable`, one per entry
        in the underlying list, with the same specification as above.

        Parameters
        ----------
        f : `callable` or `iterable` of `callable`
            Callable to wrap each element with. If an iterable of callables
            (think list) is passed then it **must** by the same length as
            this LazyList.

        Returns
        -------
        lazy : `LazyList`
            A new LazyList where each element is wrapped by (each) ``f``.
        """

        # We need this delayed helper function in order to ensure that f
        # is passed the actual instantiated object and not the callable itself.
        def delayed(delay_f: Callable[[T], U], delay_x: Callable[[], T]) -> U:
            return delay_f(delay_x())

        if isinstance(f, collections_abc.Iterable) and callable(f):
            raise ValueError(
                "It is ambiguous whether the provided argument "
                "is an iterable object or a callable."
            )

        new = cast("LazyList[Any]", self.copy())
        if isinstance(f, collections_abc.Iterable):
            f = list(f)
            if len(f) != len(new):
                raise ValueError(
                    "A callable per element of the LazyList must be passed."
                )
            new._callables = [
                partial(delayed, one_f, x) for one_f, x in zip(f, new._callables)
            ]
        else:
            new._callables = [partial(delayed, f, x) for x in new._callables]
        return new

    def repeat(self, n: int) -> LazyList[T]:
        r"""
        Repeat each item of the underlying LazyList ``n`` times. Therefore,
        if a list currently has ``D`` items, the returned list will contain
        ``D * n`` items and will return immediately (method is lazy).

        Parameters
        ----------
        n : `int`
            The number of times to repeat each item.

        Returns
        -------
        lazy : `LazyList`
            A LazyList where each element returns each item of the provided
            iterable, optionally with `f` applied to it.

        Examples
        --------
        >>> from menpo.base import LazyList
        >>> ll = LazyList.init_from_list([0, 1])
        >>> repeated_ll = ll.repeat(2)  # Returns immediately
        >>> items = list(repeated_ll)   # [0, 0, 1, 1]
        """
        new = self.copy()
        new._callables = list(chain(*zip(*[new._callables] * n)))
        return new

    def copy(self) -> Self:
        r"""
        Generate an efficient copy of this LazyList - copying the underlying
        callables will be lazy and shallow (each callable will **not** be
        called nor copied) but they will reside within in a new `list`.

        Returns
        -------
        ``type(self)``
            A copy of this LazyList.
        """
        new = super().copy()
        new._callables = list(self._callables)
        return new

    def __add__(self, other: Iterable[Any]) -> LazyList[Any]:
        r"""
        Create a new LazyList from this list and the given list. The passed list
        items will be concatenated to the end of this list to give a new
        LazyList that contains the concatenation of the two lists.

        If a Python list is passed then the elements are wrapped in a function
        that just returns their values to maintain the callable nature of
        LazyList elements.

        Parameters
        ----------
        other : `collections.abc.Sequence`
            Sequence to concatenate with this list.

        Returns
        -------
        lazy : `LazyList`
            A new LazyList formed of the concatenation of this list and
            the ``other`` list.

        Raises
        ------
        ValueError
            If other is not a LazyList or an Iterable
        """
        if isinstance(other, LazyList):
            return LazyList(self._callables + other._callables)
        elif isinstance(other, collections_abc.Iterable):
            return self + LazyList.init_from_iterable(other)
        else:
            raise ValueError(
                "Can only add another LazyList or an Iterable to a LazyList "
                "- {} is neither".format(type(other))
            )

    def __str__(self) -> str:
        return describe(self, {"n_items": len(self)})


def partial_doc(func: Callable[..., T], *args: Any, **kwargs: Any) -> partial[T]:
    r"""
    Return a partial function but the __doc__ attached to the returned
    partial. Note that no effort is made to correct the docstring for
    any parameters that are covered by the partial.

    Parameters
    ----------
    func : `callable`
        The func to partial and whose docs should be copied.
    args : ...
        Any arguments to partial.
    kwargs : `dict`
        Any keyword arguments to partial.

    Returns
    -------
    p_func : `callable`
        The partially wrapped func with __doc__ attached.
    """
    p = partial(func, *args, **kwargs)
    p.__doc__ = func.__doc__
    return p


def copy_landmarks_and_path(source: Landmarkable, target: T) -> T:
    r"""
    Transfers over the landmarks and path, if any, from one object to another.
    This should be called in conversion and copy functions.

    See `.as_masked()` on :map:`Image` as an example of usage.

    Parameters
    ----------
    source : :map:`Landmarkable`
        The object who's landmarks and path, if any, will be copied
    target : :map:`Landmarkable`
        The object who will have landmarks and path set on

    Returns
    -------
    target : :map:`Landmarkable`
        The updated target.
    """
    if source.has_landmarks:
        cast("Landmarkable", target).landmarks = source.landmarks
    if hasattr(source, "path"):
        setattr(target, "path", getattr(source, "path"))  # set by the importers
    return target
