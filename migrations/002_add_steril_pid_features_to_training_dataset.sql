-- Add steril PID anomaly feature columns to t_training_dataset
-- Run once on SQL Server database used by supervisor training flow.

IF EXISTS (SELECT * FROM INFORMATION_SCHEMA.TABLES WHERE TABLE_NAME = 't_training_dataset')
BEGIN
    IF COL_LENGTH('t_training_dataset', 'steril_zone1_pid_avg_15pts') IS NULL
        ALTER TABLE t_training_dataset ADD steril_zone1_pid_avg_15pts FLOAT NULL;

    IF COL_LENGTH('t_training_dataset', 'steril_zone2_pid_avg_15pts') IS NULL
        ALTER TABLE t_training_dataset ADD steril_zone2_pid_avg_15pts FLOAT NULL;

    IF COL_LENGTH('t_training_dataset', 'steril_zone1_pid_zscore') IS NULL
        ALTER TABLE t_training_dataset ADD steril_zone1_pid_zscore FLOAT NULL;

    IF COL_LENGTH('t_training_dataset', 'steril_zone2_pid_zscore') IS NULL
        ALTER TABLE t_training_dataset ADD steril_zone2_pid_zscore FLOAT NULL;

    IF COL_LENGTH('t_training_dataset', 'steril_pid_zone1_std_30min') IS NULL
        ALTER TABLE t_training_dataset ADD steril_pid_zone1_std_30min FLOAT NULL;

    IF COL_LENGTH('t_training_dataset', 'steril_pid_zone2_std_30min') IS NULL
        ALTER TABLE t_training_dataset ADD steril_pid_zone2_std_30min FLOAT NULL;

    PRINT 't_training_dataset updated with steril PID feature columns';
END
ELSE
BEGIN
    PRINT 't_training_dataset does not exist. Create the table first, then rerun this migration.';
END
