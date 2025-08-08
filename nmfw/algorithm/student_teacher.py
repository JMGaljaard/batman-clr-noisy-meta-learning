import torch

from nmfw.algorithm import BaseAlgorithm
from nmfw.learner.contrastive import ContrastiveLoss
from nmfw.util.dataset import unfold_target
from nmfw.util.dataset.splits import pre_process_task
from nmfw.util.experiment import MetaBatchStatistic
from nmfw.util.experiment.statistics import TeacherStatistics


class StudentTeacherAlgorithm(BaseAlgorithm):

    def perform_backward(self, hp_conf, inner_learner, model_avg, outer_loss, task, mb_stat: MetaBatchStatistic):
        """
        Perform backward phase using learner
        :param hp_conf:
        :param inner_learner:
        :param model_avg:
        :param outer_loss:
        :param task:
        :return:
        """
        if self._config.learner_config.first_order:
            # First-order learner needs to be able to merge the gradients before adapting.
            teacher = self.meta_learner.merge_grad(outer_loss,
                                                   task=task,
                                                   loss_fn=self.loss_fn,
                                                   inner_learner=model_avg if model_avg else inner_learner,
                                                   alpha=hp_conf.task_lr)
            # (train_input, train_target, test_input, test_target) = pre_process_task(task, self.loss_fn)
            # train_target, train_target_gt = unfold_target(train_target)
            # test_target, test_target_gt = unfold_target(test_target)
            # with torch.no_grad():
            #     # Collect statistics for teacher Module retrieved from merge_grad. Using no-grad to prevent tracking
            #     # gradients to speed up process.
            #     train_teacher_pred, test_teacher_pred = teacher(train_input), teacher(test_input)
            #     if isinstance(self.loss_fn, ContrastiveLoss):
            #         train_loss = self.loss_fn(train_teacher_pred, train_target, train_target_gt)
            #         test_loss = self.loss_fn(test_teacher_pred, test_target, test_target_gt)
            #         train_loss_gt, test_loss_gt = None, None
            #     else:
            #
            #         train_loss, test_loss = self.loss_fn(train_teacher_pred, train_target), \
            #                                 self.loss_fn(test_teacher_pred, test_target)
            #         train_loss_gt, test_loss_gt = \
            #             None, None # self.loss_fn(train_teacher_pred, train_target_gt) if train_target_gt is not None else None,\
            #     #            None # TODO: fixme!
            #     train_acc, train_acc_gt = self.acc_fn(train_teacher_pred, train_target, train_target_gt)
            #     test_acc, test_acc_gt = self.acc_fn(test_teacher_pred, test_target, test_target_gt)
            #     inner_teach_stat = TeacherStatistics(train_acc, train_acc_gt, train_loss, train_loss_gt)
            #     outer_teach_stat = TeacherStatistics(test_acc, test_acc_gt, test_loss, test_loss_gt)
            #     # Collect teacher statistics.
            #     mb_stat.merge_teacher_stat(inner_teach_stat, outer_teach_stat)

        else:
            # Perform backward through the inner loop of the task specific learner, i.e. BaseLearner.
            outer_loss.backward()
