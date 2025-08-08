import logging
from functools import reduce
from typing import Tuple, Callable, List, Optional

import torch


def _get_dims(parameters: List[torch.Tensor]) -> List[Tuple[int, ...]]:
    """
    Function to get dimensions of PyTorch module's parameter list. Assumes data `module.data` is not None.
    Args:
        parameters (List[torch.Tensor]): Parameter list of PyTorch module.

    Returns: List of tuples corresponding to the shapes of the Parameters in the ParameterList.

    """
    dim_list = []
    for module_params in parameters:
        dim_list.append(module_params.data.shape)
    return dim_list


def unflatten_tensor(tensor: torch.Tensor,
                     shape_list: List[Tuple] = None,
                     module: Optional[torch.nn.Module] = None) -> List[torch.Tensor]:
    """
    Function to unflatten a Tensor back to a parameter list. E.g. allows for mapping a single vector back to a
    usable parameter list to create a meta-gradient update.
    Args:
        tensor (torch.Tensor): 1-D vector, to be mapped back to the dimensions of a Module
        shape_list (List[Tuple]): A dimension list corresponding to the Module parameter_list for the vector
        to be mapped back to.

    Returns: List of `torch.Tensor` of the shapes corresponding to the original parameter list provided by the Module
    that was unflattened.
    """
    if not (module or shape_list):
        msg = f"""Was passed tensor without reference dimensions to unpack into. Provide either a reference to the
        original torch.nn.Module, or a dimension list passed by the flatten function."""
        logging.log(logging.FATAL, msg=msg)
        raise Exception(msg)

    if module is not None:
        shape_list = _get_dims(list(module.parameters()))
    parameter_list = []
    offset = 0

    for shape in shape_list:
        parameter_count = reduce(lambda x, y: x * y, shape)
        parameter_list.append(tensor[offset:offset + parameter_count].view(shape))
        offset += parameter_count
    return parameter_list


def flatten(params: List[torch.Tensor],
            cllble: Callable[[torch.Tensor], torch.Tensor] = lambda x: x) -> Tuple[torch.Tensor, List[Tuple[int, ...]]]:
    """
    Function to map List of Tensors (or Parameters) to a flattened grad. See unflatten to see how the original
    Parameters can be re-constructed after performing operation on the different grads.
    Args:
        params (List[Tensor]):
        cllble (Callable[[torch.Tensor], torch.Tensor]): Function to extract tensor feature. Defaults to one-to-one
        mapping of the input.

    Returns: Tuple contianing the flattened `torch.Tensor` (LHS) as well as a dimension list (RHS) for unpacking the
    flattened parameters back to the original shape.

    """
    dimension_list = _get_dims(params)
    # Create flat parameters by concatenating (cat) and using -1 to infer the size needed to resize by torch.
    # Contiguous is required to ensure that the data is in a continuous block of memory.
    flat_params = torch.cat([cllble(module_params).contiguous().view(-1) for module_params in params])
    return flat_params, dimension_list


def flatten_data(module: torch.nn.Module) -> Tuple[torch.Tensor, List[Tuple[int, ...]]]:
    """
    Helper function to pass wrapped function to extract data of Tensor and map to an 1-d vector.
    Args:
        module ():

    Returns:

    """
    extract = lambda params: params.data
    return flatten(list(module.parameters()), extract)


# noinspection PyUnusedLocal
def flatten_grad(module: torch.nn.Module,
                 gradients: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, List[Tuple[int, ...]]]:
    """
    Helper function to pass wrapped function to extract grad of Tensor and map to an 1-d vector.
    Args:
        module ():

    Returns:

    """
    extract = lambda grad: grad
    # Perform unpacking of tuple to list
    return flatten([*gradients], extract)


