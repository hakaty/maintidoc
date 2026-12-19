CREATE TABLE ticket_workflows (
    workflow_id uuid PRIMARY KEY,
    user_id varchar(64) NOT NULL REFERENCES maintenance_users,
    equipment_id varchar(32) NOT NULL REFERENCES equipment,
    title varchar(120) NOT NULL,
    description varchar(2000) NOT NULL,
    decision text CHECK (decision IN ('approve', 'reject')),
    decided_at timestamptz,
    approval_expires_at timestamptz,
    token_digest bytea UNIQUE,
    write_attempts smallint NOT NULL DEFAULT 0 CHECK (write_attempts BETWEEN 0 AND 2),
    ticket_id varchar(32) UNIQUE REFERENCES tickets
);
