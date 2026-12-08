-- Safe to run many times.
create extension if not exists vector;

create table if not exists jobs (
  id            bigserial primary key,
  source        text not null,               -- greenhouse | lever | ashby
  company       text not null,               -- board token
  company_name  text not null,
  ext_id        text not null,               -- id inside the ATS
  title         text not null,
  location      text not null default '',
  remote        boolean not null default false,
  url           text not null,
  description   text not null default '',
  posted_at     timestamptz,
  content_hash  text not null,
  fields        jsonb,                       -- LLM-extracted facts; null until parsed
  parsed_hash   text,                        -- content_hash when fields were made
  embedding     vector(384),
  tsv           tsvector generated always as (to_tsvector('english', title || ' ' || description)) stored,
  first_seen    timestamptz not null default now(),
  last_seen     timestamptz not null default now(),
  closed_at     timestamptz,                 -- set when the posting disappears from its board
  unique (source, company, ext_id)
);
create index if not exists jobs_tsv_idx on jobs using gin (tsv);
create index if not exists jobs_embedding_idx on jobs using hnsw (embedding vector_cosine_ops);
create index if not exists jobs_open_idx on jobs (closed_at) where closed_at is null;

create table if not exists users (
  id            bigserial primary key,
  telegram_id   bigint not null unique,
  name          text,
  resume_text   text,
  profile       jsonb,                       -- LLM-extracted from the resume
  prefs         jsonb not null default '{}', -- wants and dealbreakers (models.Prefs)
  active        boolean not null default true,
  created_at    timestamptz not null default now()
);

create table if not exists matches (
  id            bigserial primary key,
  user_id       bigint not null references users(id) on delete cascade,
  job_id        bigint not null references jobs(id) on delete cascade,
  score         int not null,
  reasons       jsonb not null default '[]',
  missing       jsonb not null default '[]',
  sent_at       timestamptz not null default now(),
  feedback      smallint,                    -- 1 good match, -1 not for me
  feedback_at   timestamptz,
  unique (user_id, job_id)
);

create table if not exists messages (           -- chat memory for the agent
  id            bigserial primary key,
  user_id       bigint not null references users(id) on delete cascade,
  role          text not null,
  content       text not null,
  created_at    timestamptz not null default now()
);
create index if not exists messages_user_idx on messages (user_id, id);
