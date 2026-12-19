CREATE TABLE equipment (
    equipment_id varchar(32) PRIMARY KEY,
    name text NOT NULL,
    equipment_type text NOT NULL,
    model text NOT NULL,
    serial_number text NOT NULL UNIQUE,
    location text NOT NULL,
    status text NOT NULL CHECK (status IN ('operational', 'maintenance', 'retired'))
);

CREATE TABLE maintenance_users (
    user_id varchar(64) PRIMARY KEY,
    enabled boolean NOT NULL DEFAULT true
);

CREATE TABLE access_groups (
    group_id varchar(64) PRIMARY KEY
);

CREATE TABLE memberships (
    user_id varchar(64) REFERENCES maintenance_users,
    group_id varchar(64) REFERENCES access_groups,
    PRIMARY KEY (user_id, group_id)
);

CREATE TABLE equipment_grants (
    group_id varchar(64) REFERENCES access_groups,
    equipment_id varchar(32) REFERENCES equipment,
    PRIMARY KEY (group_id, equipment_id)
);

CREATE TABLE interventions (
    intervention_id varchar(32) PRIMARY KEY,
    equipment_id varchar(32) NOT NULL REFERENCES equipment,
    intervention_date date NOT NULL,
    intervention_type text NOT NULL,
    description text NOT NULL,
    technician_id varchar(64) NOT NULL REFERENCES maintenance_users,
    status text NOT NULL CHECK (status IN ('completed', 'cancelled'))
);

CREATE TABLE tickets (
    ticket_id varchar(32) PRIMARY KEY,
    equipment_id varchar(32) NOT NULL REFERENCES equipment,
    title text NOT NULL,
    description text NOT NULL,
    status text NOT NULL CHECK (status IN ('open', 'in_progress', 'closed')),
    created_at timestamptz NOT NULL,
    created_by varchar(64) NOT NULL REFERENCES maintenance_users
);

CREATE INDEX interventions_equipment_date_idx
    ON interventions (equipment_id, intervention_date DESC);
CREATE INDEX tickets_equipment_status_idx ON tickets (equipment_id, status);
