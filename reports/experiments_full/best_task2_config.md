# Best Task 2 Configuration (V2)

- Dataset revision: `0368689efc5180c607c46044a6219ca12649c4d6`
- Best config: **C4**
- Run: `T2-C4_seed42-full`
- Full macro-F1: **99.963%**
- Pitch macro-F1: **99.963%**
- ECE: 0.0001
- Checkpoint: `/content/drive/MyDrive/MSMD/training_outputs/checkpoints_full/T2-C4_seed42-full/best.pt`

```text
 rank config            run_id                         dataset_revision  best_epoch  val_macro_f1  full_acc  full_macro_f1  full_top2  full_ece  full_auc  pitch_macro_f1      n                                                                              checkpoint
    1     C4 T2-C4_seed42-full 0368689efc5180c607c46044a6219ca12649c4d6           7        99.967    99.963         99.963     99.999    0.0001    1.0000          99.963 470608 /content/drive/MyDrive/MSMD/training_outputs/checkpoints_full/T2-C4_seed42-full/best.pt
    2     C1 T2-C1_seed42-full 0368689efc5180c607c46044a6219ca12649c4d6           7        99.973    99.962         99.962    100.000    0.0002    1.0000          99.962 470608 /content/drive/MyDrive/MSMD/training_outputs/checkpoints_full/T2-C1_seed42-full/best.pt
    3     C3 T2-C3_seed42-full 0368689efc5180c607c46044a6219ca12649c4d6           6        99.961    99.950         99.950    100.000    0.0001    1.0000          99.949 470608 /content/drive/MyDrive/MSMD/training_outputs/checkpoints_full/T2-C3_seed42-full/best.pt
    4     C2 T2-C2_seed42-full 0368689efc5180c607c46044a6219ca12649c4d6           7        45.290    45.832         44.882     73.898    0.0696    0.7327          42.031 470608 /content/drive/MyDrive/MSMD/training_outputs/checkpoints_full/T2-C2_seed42-full/best.pt
```
