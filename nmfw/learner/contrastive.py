from __future__ import annotations

import numpy as np

import torch


class ContrastiveLoss(torch.nn.Module):

    def __init__(self, temperature: float = 0.07):
        super(ContrastiveLoss, self).__init__()
        self.similarity = torch.nn.CosineSimilarity(dim=-1)
        self.temperature = temperature

    def correlation_mask(self, embeddings, views):
        n, samples = len(embeddings), len(embeddings) // views
        # Create diagonal
        mask, offset = torch.eye(samples, dtype=bool, device=embeddings.device), samples
        # Create offset samples. Alternatively use for loop, or diag(mask, +-batch_size)
        return mask, offset

    def forward(self, embeddings, labels):
        """
        Forward to get contrastive loss on embeddings, following definition in SimCLR.
        Args:
            embeddings:
            *args:
            **kwargs:

        Returns:

        """
        bs, samples = len(embeddings), len(embeddings) // 2
        pos_mask, roll_offset = self.correlation_mask(embeddings)
        # Calculate similarities between embeddings in a pair-wise fashion
        sim_mat = self.similarity(embeddings.unsqueeze(1), embeddings.unsqueeze(0))
        # Select positive samples, excluding self/diagonal
        offset_mask = pos_mask.roll(roll_offset, dims=0)
        pos_sim_loss = sim_mat[offset_mask] / self.temperature
        # By adding a very small number (large negative) to the diagonal, they will effectively contribute 0
        # to the end product
        sim_mat[pos_mask] = M_INF = -1e10
        # Calculate negative loss
        neg_sim_loss = torch.logsumexp(sim_mat / self.temperature, dim=-1)

        return (-pos_sim_loss + neg_sim_loss).mean()


class GeneralDCL(ContrastiveLoss):
    """
    Generalized implementation of Contrastive Loss, Allowing for uncorrelated computation as proposed in the paper
    DCL.
    """

    def __init__(self,
                 temperature: float = 0.07,
                 uncorrelated: bool = False,
                 ways: int = 5,
                 shots: int = 5,
                 query: int = 5,
                 augmentations: int = 2,
                 query_augmentations: int = 2,
                 oracle: bool = False):
        """

        Args:
            temperature (float, 0.07): Distribution scaling constant.
            uncorrelated (bool, False): Indicator for learning with DCL style loss or SimCLR style loss.
            ways (int, 5): Number of ways in a FSL contrastive task.
            shots (int, 5): Number fo shots in a FSL contrastive task.
            query (int, 5): Number of query shots.
            augmentations (int, 2): Number of views to generate.
            oracle (bool, False): Whether or not an oracle style learner is needed, depends on child implementation.
        """
        super().__init__()
        # logging.warning(f"Running with{'out ' if not oracle else ' '} oracle")
        self.similarity = torch.nn.CosineSimilarity(dim=-1)
        self.temperature = temperature
        self.uncorrelated = uncorrelated
        self.SMALL_NUM = torch.log(torch.tensor(1e-45, device='cuda'))
        self.ways = ways
        self.shots = shots
        self.query = query
        self.augmentations = augmentations
        self.query_augmentations = query_augmentations
        self.oracle = oracle

    @staticmethod
    def oracle_true_positive_mask(labels: torch.Tensor):
        """
        Static method to compute matrix fro row/column wise tensor describingh which samples have the same layout.
        In case noisy labels are equal to each other, this will effectively give the same matrix as the DCL selection
        matrix.

        Examples:
            labels = torch.tensor([1, 1, 2])    # Example labels for noisy 3-way 1-shot FSL instance
            mask =  GeneralDCL.oracle_true_positive_mask([labels, labels])
            mask.type(torch.int)                # Gives back DCL + filtered out noisy samples for noisy 3-way 1-shot
            > tensor([[1, 1, 0, 1, 1, 0],
                      [1, 1, 0, 1, 1, 0],
                      [0, 0, 1, 0, 0, 1],
                      [1, 1, 0, 1, 1, 0],
                      [1, 1, 0, 1, 1, 0],
                      [0, 0, 1, 0, 0, 1]], dtype=torch.int32)

            labels = torch.tensor([0, 1, 2])   # Example labels for clean 3-way 1-shot FSL instance
            mask =  GeneralDCL.oracle_true_positive_mask([labels, labels])
            mask.type(torch.int)                # Gives back the same as DCL
            > tensor([[1, 0, 0, 1, 0, 0],
                      [0, 1, 0, 0, 1, 0],
                      [0, 0, 1, 0, 0, 1],
                      [1, 0, 0, 1, 0, 0],
                      [0, 1, 0, 0, 1, 0],
                      [0, 0, 1, 0, 0, 1]], dtype=torch.int32)


        Args:
            labels (Tuple[torch.Tensor, torch.Tensor]): Tuple containing (potentially) noisy and ground thruth labels.
                Labels need not be underlying labels, as long as they are consistent within a FSL instance.

        Returns:
            Boolean torch.Tensor for the positions where samples ahve th esame labels. Note that this is a single
            block-diagonal symmetric matrix for oracle based computations.

        """
        # TODO: Verify whether we get raw, or concatenated labels for each fo the
        # assert isinstance(labels, tuple)
        if isinstance(labels, tuple) or len(labels.shape) == 2:
            noisy_labels, clean_labels = labels
        else:
            noisy_labels, clean_labels = labels, labels
        # Get label similarity matrix (labels x labels in size)
        same_labels = clean_labels.reshape(-1, 1) == clean_labels.reshape(1, -1)
        # Repeat along each direction once to get the selection matrix for ODCL.
        selection = same_labels.repeat(2, 2)
        return selection

    def forward(self, embeddings, labels, *args, augmentations = None):
        """
        Forward to get contrastive loss on embeddings. This allows to directly compute the infoNCE, DCL losses. Through
        the lens of a generalized implementation.

        Future will also support WDCL, and ODCL for contrastive pre-training.
        Args:
            embeddings: Embeddings of
            labels (Tuple[torch.Tensor, torch.Tensor], *): Labels (noisy, ground truth) of an (augmented) batch of
                embeddings. Required in case when an `oracle` DCL like loss needs to be computed (based on labels).

        Returns:
            Loss (averaged) based on requested computation.

        """
        support_samples, query_samples = self.ways * self.shots * self.augmentations, self.ways * self.query * self.query_augmentations

        if len(embeddings) == query_samples:
            views = self.query_augmentations
        else:
            views = self.augmentations

        if augmentations:
            views = augmentations
        n = len(embeddings)
        views = n // len(labels)
        # Mask of all positives, number samples
        pos_mask, num_samples = self.correlation_mask(embeddings, views)

        # Calculate similarities between embeddings with themselves. Gives square symmetric tensor (n x x)
        # Cosine similarity between all vectors, doesnt require normalization to be done
        sim_mat = self.similarity(embeddings.unsqueeze(1), embeddings.unsqueeze(0))
        # Select positive samples, excluding self/diagonal, for each view (configurable)
        diag = torch.eye(n, dtype=bool, device=pos_mask.device)
        # Selects all 'positive' views from the support set, excluding self.
        offset_mask = pos_mask.repeat((views, views)) ^ diag
        # The same as the positive components as torch.cat(DCL(a, b), DCL(b, a))
        pos_sim_loss = - torch.logsumexp(sim_mat[offset_mask].view(n, views - 1) / self.temperature, dim=-1) / (views - 1)
        # By adding a small number (SMALL_NUM) the entries contribute net. 0 in the logsumexp due to numerical precision
        if self.uncorrelated:
            # Perform DCL, first select only negative samples
            negatives = sim_mat[~(diag + offset_mask)].reshape(n, n - views)
            # negatives = ~(diag + offset_mask) * self.SMALL_NUM
            neg_sim_loss = torch.logsumexp(negatives / self.temperature, dim=1)
            return (pos_sim_loss + neg_sim_loss).mean()
        elif self.oracle:
            known_mask = GeneralDCL.oracle_true_positive_mask(labels)
            pos_mask = torch.ones_like(known_mask, device=known_mask.device) ^ (known_mask ^ diag)
            pos_sim_loss = - torch.logsumexp((sim_mat + self.SMALL_NUM * pos_mask) / self.temperature, dim=1)
            sim_mat[known_mask] += self.SMALL_NUM
        else:
            # Perform simCLR
            negatives = sim_mat[~diag].reshape(sim_mat.shape[0], -1)
            neg_sim_loss = torch.logsumexp(negatives / self.temperature, dim=-1)
            # Using that -log(exp(a)/sum(exp(b))) = -a + log(sum(exp(b)))
            return (pos_sim_loss + neg_sim_loss).mean()

        # Effectively compute the denominator for the contrastive loss.
        neg_sim_loss = torch.logsumexp(sim_mat / self.temperature, dim=-1)
        # Addition instead of subtraction due to negative factor.
        return (pos_sim_loss + neg_sim_loss).mean() * (2 if self.uncorrelated else 1)


class SupervisedContrastiveLoss(GeneralDCL):
    """
    Supervisded (proposed) loss. Under noise free assumption, this will be equivalent to O-DCL option from
    GeneralDCL implementation.
    """

    def correlation_mask(self, embeddings, labels):
        n, samples = len(embeddings), len(embeddings) // 2
        # Create diagonal supervised block diagonal matrix.
        mask, offset = torch.eq(labels, labels.view(1, -1).T), samples
        # Create offset samples. Alternatively use for loop, or diag(mask, +-batch_size)
        return mask, offset

    def forward(self, embeddings, labels, labels_gt):
        """
        Forward to get contrastive loss on embeddings. This allows to directly compute the infoNCE, DCL losses. Through
        the lens of a generalized implementation.

        Future will also support WDCL, and ODCL for contrastive pre-training.
        Args:
            embeddings: Embeddings of
            labels (Tuple[torch.Tensor, torch.Tensor], *): Labels (noisy, ground truth) of an (augmented) batch of
                embeddings. Required in case when an `oracle` DCL like loss needs to be computed (based on labels).

        Returns:
            Loss (averaged) based on requested computation.

        """
        n, samples = len(embeddings), len(embeddings) // self.augmentations
        pos_mask, roll_offset = self.correlation_mask(embeddings, labels)
        # Calculate similarities between embeddings with themselves. Gives square matrix
        # Cosine similarity between all vectors, doesn't require normalization to be done
        sim_mat = self.similarity(embeddings.unsqueeze(1), embeddings.unsqueeze(0))
        # Select positive samples, excluding self/diagonal
        positive_mask = pos_mask.repeat(self.augmentations, self.augmentations)
        if self.uncorrelated:
            # Get every positive sample except the self similairty
            pos_mask = torch.ones_like(positive_mask, dtype=bool) ^ \
                       (positive_mask ^ torch.eye(len(labels), device=positive_mask.device, dtype=bool)
                        .repeat(self.augmentations, self.augmentations))
        else:
            pos_mask = torch.ones_like(positive_mask, dtype=bool) ^ \
                       (positive_mask ^ torch.eye(n, device=positive_mask.device, dtype=bool))
        # By adding a small number to this (large negative), their contribution will be zero, so no selection/view is
        # needed.
        pos_sim_loss = - torch.logsumexp((sim_mat + self.SMALL_NUM * pos_mask) / self.temperature, dim=-1)

        # Remove all positive samples, including diagonal, leaving only 'negative' samples
        sim_mat[positive_mask] += self.SMALL_NUM
        # By adding a small number (SMALL_NUM) the entries contribute net. 0 in the logsumexp due to numerical precision

        # Effectively compute the denominator for the contrastive loss.
        neg_sim_loss = torch.logsumexp(sim_mat / self.temperature, dim=-1)
        # Addition instead of subtraction due to negative factor and log-trick.
        # -log(a/b) = -log(a) + log(b)
        return (pos_sim_loss + neg_sim_loss).mean() * (2 if self.uncorrelated else 1)


def contrastive_forward(learner, X, Y, Y_gt, loss_fn, indices_samples, indices_labels):
    """
    Generic contrastive forward that allows to automaticaly forward batched and non-batched contrastive tasks.
    Currently supports 'sliced' minibatches and batched minibatches. See also the different subsamplers in
    `nmfw.learner.samplers`.
    Args:
        learner (torch.nn.Module): (Inner) learner to perform forward with.
        X (torch.Tensor): Tensor containing support/query samples.
        Y (torch.Tensor): Tensor containgin support/query lables.
        Y_gt (torch.Tensor): Tensor containgin support/query with groundtruth (clean) labels, in case of noisy training.
        loss_fn (torch.nn.Module): Module implementing loss, e.g. GeneralDCL.
        indices_samples (np.array, slice): Indices to be used in the contrastive loss.
        indices_labels (np.array, slice): Indices to be used in the contrastive loss.

    Returns:
        prediction, loss, gt_loss, indices_samples, indices_labels, where the indices are updated according to the
        unique forward optimization, to prevent duplicate forwards.

    """
    if hasattr(indices_samples, 'shape') and len(indices_samples.shape) > 1:
        # In case a batched sampler is used. With reverse we can re-construct the embeddings as if we were to add...
        unique_indices, reverse = np.unique(indices_samples.flatten(), return_inverse=True)
        prediction = learner.forward(X[unique_indices])
        # To check that theyh are roughly equivalent (meta-batch statistics are different sighlty
        # torch.allclose(learner.forward(support_X[indices_samples.flatten()]), torch.hstack([learner.forward(support_X[unique_indices.flatten()])])[reverse], atol=0.045)
        # Or similarlty the diagonal of the following should be roughly equal to eye
        # torch.cosine_similarity(learner.forward(support_X[indices_samples.flatten()]).unsqueeze(1), torch.hstack([learner.forward(support_X[unique_indices.flatten()])])[reverse].unsqueeze(0), dim=-1)
        # Get the index in the utilized unique indices.
        unique_lookup = np.searchsorted(unique_indices, indices_samples)
        loss = sum([loss_fn(prediction[i_s.flatten()], Y[i_l]) for i_s, i_l in
                    zip(unique_lookup, indices_labels)]) / len(indices_samples)

        indices_labels = indices_labels.flatten()
        # Reconstruct
        prediction = prediction[reverse]
        gt_loss = None
    else:
        prediction = learner.forward(X[indices_samples])
        loss = loss_fn(prediction, Y[indices_labels],  Y_gt[indices_labels] if Y_gt is not None else None)
        gt_loss = None
    return prediction, loss, gt_loss, indices_samples, indices_labels


class ImplicitSupervisedContrastiveLoss(GeneralDCL):

    def forward(self, embeddings, labels, *args, augmentations = None):
        """
        Forward to get contrastive loss on embeddings using implicit supervised approach idea: likley samples
        within in a class are positives, whereas those outside the class are likely negatives

        Future will also support WDCL, and ODCL for contrastive pre-training.
        Args:
            embeddings: Embeddings of
            labels (Tuple[torch.Tensor, torch.Tensor], *): Labels (noisy, ground truth) of an (augmented) batch of
                embeddings. Required in case when an `oracle` DCL like loss needs to be computed (based on labels).

        Returns:
            Loss (averaged) based on requested computation.

        """
        support_samples, query_samples = self.ways * self.shots * self.augmentations, self.ways * self.query * self.query_augmentations

        if len(embeddings) == query_samples:
            views = self.query_augmentations
        else:
            views = self.augmentations

        if augmentations:
            views = augmentations
        n, samples = len(embeddings), len(embeddings) // views

        # Mask of all positives, number samples
        pos_mask, num_samples = self.correlation_mask(embeddings, views)

        # Calculate similarities between embeddings with themselves. Gives square symmetric tensor (n x x)
        # Cosine similarity between all vectors, doesnt require normalization to be done
        sim_mat = self.similarity(embeddings.unsqueeze(1), embeddings.unsqueeze(0))
        # Select positive samples, excluding self/diagonal, for each view (configurable)
        diag = torch.eye(n, dtype=bool, device=pos_mask.device)
        # Selects all 'positive' views from the support set, excluding self.
        offset_mask = pos_mask.repeat((views, views)) ^ diag
        # The same as the positive components as torch.cat(DCL(a, b), DCL(b, a))
        pos_sim_loss = - torch.logsumexp(sim_mat[offset_mask].view(n, views - 1) / self.temperature, dim=-1) / (views - 1)
        # By adding a small number (SMALL_NUM) the entries contribute net. 0 in the logsumexp due to numerical precision
        if self.uncorrelated:
            # Perform DCL, first select only negative samples
            negatives = sim_mat[~(diag + offset_mask)].reshape(n, n - views)
            # negatives = ~(diag + offset_mask) * self.SMALL_NUM
            neg_sim_loss = torch.logsumexp(negatives / self.temperature, dim=1)
            return (pos_sim_loss + neg_sim_loss).mean()
        elif self.oracle:
            known_mask = GeneralDCL.oracle_true_positive_mask(labels)
            pos_mask = torch.ones_like(known_mask, device=known_mask.device) ^ (known_mask ^ diag)
            pos_sim_loss = - torch.logsumexp((sim_mat + self.SMALL_NUM * pos_mask) / self.temperature, dim=1)
            sim_mat[known_mask] += self.SMALL_NUM
        else:
            # Perform simCLR
            negatives = sim_mat[~diag].reshape(sim_mat.shape[0], -1)
            neg_sim_loss = torch.logsumexp(negatives / self.temperature, dim=-1)
            # Using that -log(exp(a)/sum(exp(b))) = -a + log(sum(exp(b)))
            return (pos_sim_loss + neg_sim_loss).mean()

        # Effectively compute the denominator for the contrastive loss.
        neg_sim_loss = torch.logsumexp(sim_mat / self.temperature, dim=-1)
        # Addition instead of subtraction due to negative factor.
        return (pos_sim_loss + neg_sim_loss).mean() * (2 if self.uncorrelated else 1)