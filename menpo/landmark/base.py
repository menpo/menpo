from __future__ import annotations

import fnmatch
from collections import OrderedDict
from collections.abc import MutableMapping
from typing import TYPE_CHECKING, Any, Self

from menpo.base import Copyable, describe
from menpo.transform.base import Transformable

if TYPE_CHECKING:
    from collections.abc import Iterator

    from menpo._typing import TransformFunc
    from menpo.shape.labelled import LabelledPointUndirectedGraph
    from menpo.shape.pointcloud import PointCloud
    from menpo.transform.base import Transform


class Landmarkable(Copyable):
    r"""
    Abstract interface for object that can have landmarks attached to them.
    Landmarkable objects have a public dictionary of landmarks which are
    managed by a :map:`LandmarkManager`. This means that
    different sets of landmarks can be attached to the same object.
    Landmarks can be N-dimensional and are expected to be some
    subclass of :map:`PointCloud` or :map:`LabelledPointUndirectedGraph`.
    """

    def __init__(self) -> None:
        self._landmarks: LandmarkManager | None = None

    @property
    def n_dims(self) -> int:
        """
        The total number of dimensions.

        :type: `int`
        """
        raise NotImplementedError()

    @property
    def landmarks(self) -> LandmarkManager:
        """
        The landmarks object.

        :type: :map:`LandmarkManager`
        """
        if self._landmarks is None:
            self._landmarks = LandmarkManager()
        return self._landmarks

    @landmarks.setter
    def landmarks(self, value: LandmarkManager) -> None:
        """
        Landmarks setter.

        Parameters
        ----------
        value : :map:`LandmarkManager`
            The landmarks to set.
        """
        # firstly, make sure the dim is correct. Note that the dim can be None
        lm_n_dims = value.n_dims
        if lm_n_dims is not None and lm_n_dims != self.n_dims:
            raise ValueError(
                "Trying to set {}D landmarks on a {}D object".format(
                    value.n_dims, self.n_dims
                )
            )
        self._landmarks = value.copy()

    @property
    def has_landmarks(self) -> bool:
        """
        Whether the object has landmarks.

        :type: `bool`
        """
        return self._landmarks is not None and self.landmarks.n_groups != 0

    @property
    def n_landmark_groups(self) -> int:
        r"""
        The number of landmark groups on this object.

        :type: `int`
        """
        return self.landmarks.n_groups


class LandmarkManager(MutableMapping, Transformable):
    """Store for :map:`PointCloud` or ::map:`LabelledPointUndirectedGraph`
    instances associated with an object.

    Every :map:`Landmarkable` instance has an instance of this class available
    at the ``.landmarks`` property.  It is through this class that all access
    to landmarks attached to instances is handled. In general the
    :map:`LandmarkManager` provides a dictionary-like interface for storing
    landmarks. The LandmarkManager will contain instances of :map:`PointCloud`
    or :map:`LabelledPointUndirectedGraph` or subclasses thereof.
    :map:`LabelledPointUndirectedGraph` is unique in it's ability to
    include labels that refer to subsets of the underlying points that represent
    interesting semantic *labels*. These :map:`PointCloud` or
    :map:`LabelledPointUndirectedGraph` (or subclasses) are stored under
    string keys - these keys are refereed to as the **group name**. A special
    case is where there is a single unambiguous group attached to a
    :map:`LandmarkManager` - in this case ``None`` can be used as a key to
    access this sole group.

    Note that all groups stored on a :map:`Landmarkable` in it's attached
    :map:`LandmarkManager` are automatically transformed and copied with their
    parent object.
    """

    def __init__(self) -> None:
        super(LandmarkManager, self).__init__()
        self._landmark_groups: OrderedDict[str, Any] = OrderedDict()

    @property
    def n_dims(self) -> int | None:
        """
        The total number of dimensions, ``None`` when there are no groups.

        :type: `int` or ``None``
        """
        if self.n_groups == 0:
            return None
        return next(iter(self._landmark_groups.values())).n_dims

    def copy(self) -> Self:
        r"""
        Generate an efficient copy of this :map:`LandmarkManager`.

        Returns
        -------
        ``type(self)``
            A copy of this object
        """
        # The dict will be shallow copied - rectify that here
        new = Copyable.copy(self)
        for k, v in new._landmark_groups.items():
            new._landmark_groups[k] = v.copy()
        return new

    def __iter__(self) -> Iterator[str]:
        """
        Iterate over the internal landmark group dictionary.
        """
        return iter(self._landmark_groups)

    def __setitem__(self, group: str | None, value: PointCloud) -> None:
        """
        Sets a new landmark group for the given label. This can be set using
        any :map`PointCloud` subclass. Existing landmark groups will be
        replaced.

        Parameters
        ----------
        group : `string`
            Label of new group.
        value : :map:`PointCloud` or subclass
            The new landmark group to set.

        Raises
        ------
        DimensionalityError
            If the landmarks and the shape are not of the same dimensionality.
        """
        from menpo.shape import PointCloud

        if group is None:
            raise ValueError(
                "Cannot set using the key `None`. `None` has a "
                "reserved meaning for landmark groups."
            )

        # firstly, make sure the dim is correct
        n_dims = self.n_dims
        if n_dims is not None and value.n_dims != n_dims:
            raise ValueError(
                "Trying to set {}D landmarks on a {}D LandmarkManager".format(
                    value.n_dims, self.n_dims
                )
            )
        if not isinstance(value, PointCloud):
            raise ValueError("Valid types are any subclass of PointCloud")

        # Copy the landmark group so that we now own it
        lmark_group = value.copy()
        self._landmark_groups[group] = lmark_group

    def __getitem__(
        self, group: str | None = None
    ) -> PointCloud | LabelledPointUndirectedGraph:
        """
        Returns the group for the provided label.

        Parameters
        ---------
        group : `string`, optional
            The label of the group. If None is provided, and if there is only
            one group, the unambiguous group will be returned.

        Returns
        -------
        lmark_group : :map:`PointCloud` or :map:`LabelledPointUndirectedGraph`
            The matching landmarks.
        """
        if group is None:
            if self.n_groups == 1:
                group = self.group_labels[0]
            else:
                raise ValueError(
                    "Cannot use None as a key as there are {} landmark groups".format(
                        self.n_groups
                    )
                )
        return self._landmark_groups[group]

    def __delitem__(self, group: str) -> None:
        """
        Delete the group for the provided label.

        Parameters
        ---------
        group : `string`
            The label of the group.
        """
        del self._landmark_groups[group]

    def __len__(self) -> int:
        return len(self._landmark_groups)

    def __setstate__(self, state: dict[str, Any]) -> None:
        # consistency with older versions imported.
        if not isinstance(state["_landmark_groups"], OrderedDict):
            state["_landmark_groups"] = OrderedDict(state["_landmark_groups"])

        self.__dict__ = state

    def _ipython_key_completions_(self) -> list[str]:
        # Opt in to IPython tab completion - see
        # https://github.com/ipython/ipython/blob/5.2.2/docs/source/config/integrating.rst
        return list(self)

    @property
    def n_groups(self) -> int:
        """
        Total number of labels.

        :type: `int`
        """
        return len(self._landmark_groups)

    @property
    def has_landmarks(self) -> int:
        """
        Whether the object has landmarks or not

        :type: `int`
        """
        return self.n_groups != 0

    @property
    def group_labels(self) -> list[str]:
        """
        All the labels for the landmark set sorted by insertion order.

        :type: `list` of `str`
        """
        # Convert to list so that we can index immediately, as keys()
        # is a generator in Python 3
        return list(self._landmark_groups.keys())

    def keys_matching(self, glob_pattern: str) -> Iterator[str]:
        r"""
        Yield only landmark group names (keys) matching a given glob.

        Parameters
        ----------
        glob_pattern : `str`
            A glob pattern e.g. 'frontal_face_*'

        Yields
        ------
        keys: group labels that match the glob pattern
        """
        for key in fnmatch.filter(self.keys(), glob_pattern):
            yield key

    def items_matching(self, glob_pattern: str) -> Iterator[tuple[str, Any]]:
        r"""
        Yield only items ``(group, PointCloud)`` where the key matches a
        given glob.

        Parameters
        ----------
        glob_pattern : `str`
            A glob pattern e.g. 'frontal_face_*'

        Yields
        ------
        item : ``(group, PointCloud)``
            Tuple of (str, PointCloud) where the group matches the glob.
        """
        for k, v in self.items():
            if fnmatch.fnmatch(k, glob_pattern):
                yield k, v

    def _transform_inplace(self, transform: TransformFunc) -> Self:
        for group in self._landmark_groups.values():
            group._transform_inplace(transform)
        return self

    def __str__(self) -> str:
        return describe(
            self,
            {"n_groups": self.n_groups},
            [(label, self[label]) for label in self] if self.has_landmarks else None,
        )


# TODO: Deprecate this - this handles importing old-style LandmarkGroup
class LandmarkGroup(object):
    def __new__(  # type: ignore[misc]  # an old pickle of a LandmarkGroup is a new graph
        cls, *args: Any, **kwargs: Any
    ) -> LabelledPointUndirectedGraph:
        # This is a crazy hack that means when old style LandmarkGroup
        # objects are imported it is actually new-style
        # LabelledPointUndirectedGraph objects that are created.
        from menpo.shape import LabelledPointUndirectedGraph

        return LabelledPointUndirectedGraph.__new__(
            LabelledPointUndirectedGraph, *args, **kwargs
        )
