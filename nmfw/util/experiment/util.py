import logging
from typing import MutableMapping, T, Type, Dict, Any


def merge_optional(default_dict: Dict[str, Any], update_dict: Dict[str, Any]):
    """
    Function to merge dictionaries to add set parameters from update dictionary into default dictionary.
    @param default_dict: Default configuraiton dictionary.
    @type default_dict: dict
    @param update_dict: Update configuration to be merged into default configurations.
    @type update_dict: dict
    @param tpe: String representation of type of learner.
    @type tpe: str
    @return: Result of merged dictionaries.
    @rtype: dict
    """
    default_copy = default_dict.copy()
    for k, v in default_copy.items():  # pylint: disable=invalid-name
        if k in update_dict:
            if all(isinstance(e, MutableMapping) for e in (v, update_dict[k])):
                update_dict[k] = merge_optional(v, update_dict[k])
        else:
            logging.warning(f"Gotten unknown alternative mapping {k}:{v}")

    # Base case
    update = list(filter(lambda item: item[1] is not None, update_dict.items()))
    for k, v in update:  # pylint: disable=invalid-name
        if not isinstance(v, dict):
            logging.info(f'Updating {k} from {default_copy[k]} to {v}')
        default_copy[k] = v
    return default_copy


def merge_optional_dataclass(default: T, update: T, data_type: Type[T]) -> T:
    """
    Function to merge two dataclasses of same type to update a default object with an update dataclass containing
    only a few set parameters.
    @param default: Default dataclass.
    @type default: T
    @param update: Update dataclass to merge into default.
    @type update: T
    @param data_type: Type of the two dataclasses.
    @type data_type: Type[T]
    @param learner_type: String representation of learner type.
    @type learner_type: str
    @return: Instance of the passed data_type.
    @rtype: T
    """
    if isinstance(update, default.__class__):
        merged = data_type.from_dict(merge_optional(default.to_dict(), update.to_dict()))  # pylint: disable=no-member
        return merged