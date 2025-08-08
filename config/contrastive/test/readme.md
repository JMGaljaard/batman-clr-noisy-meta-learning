

## Baseline

Baseline experiment with ordinary training (that is with running only 
a noisy dataset with ordiary (cross entropy)) learning.


## CifarFS

extended: Indicates that the ODCL now also takes all other positives into account
oracle: Only removes all positive samples.


Note: This utilized a broken version of the contrastive learning approach.
## Cifarfs_v2

Now the contrastive augmentation is adapated such that the views are independently genearted
This is no longer trivially backwards compatible to the old implementation. 

