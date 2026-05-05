-- Script de création de la table t_reliability pour le calcul des KPI de fiabilité
-- À exécuter une seule fois dans la base SQL Server RG250_Supervision

IF NOT EXISTS (SELECT * FROM INFORMATION_SCHEMA.TABLES WHERE TABLE_NAME = 't_reliability')
BEGIN
    CREATE TABLE t_reliability (
        id INT PRIMARY KEY IDENTITY(1,1),
        machine_id NVARCHAR(50) NOT NULL,
        reliability_date DATE NOT NULL,
        nb_arrets INT DEFAULT 0,
        mttr_minutes FLOAT DEFAULT 0.0,
        mtbf_heures FLOAT DEFAULT 0.0,
        total_heures_arret FLOAT DEFAULT 0.0,
        created_at DATETIME DEFAULT GETDATE(),
        updated_at DATETIME,
        UNIQUE (machine_id, reliability_date)
    );
    
    CREATE INDEX idx_reliability_machine_date 
    ON t_reliability(machine_id, reliability_date DESC);
    
    PRINT 'Table t_reliability créée avec succès';
END
ELSE
BEGIN
    PRINT 'La table t_reliability existe déjà';
END
