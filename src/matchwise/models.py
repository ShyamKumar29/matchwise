"""Data shapes. LLM outputs use strict JSON schemas, so every field is required."""

from typing import Literal

from pydantic import BaseModel, Field


class JobFields(BaseModel):
    summary: str = Field(description="One sentence: what the person in this role does.")
    role_family: str = Field(
        description="One of: backend, frontend, fullstack, mobile, data, ml, devops, security, qa, "
        "product, design, sales, marketing, support, ops, finance, hr, other."
    )
    seniority: Literal["intern", "entry", "mid", "senior", "unknown"]
    is_internship: bool
    min_years_experience: int = Field(description="Minimum years of experience asked for; 0 if not stated.")
    industry: str = Field(description="The company's domain, e.g. fintech, ai, devtools, ecommerce, security, healthtech.")
    location_type: Literal["remote", "hybrid", "onsite", "unknown"]
    locations: list[str]
    skills_required: list[str]
    skills_nice: list[str]
    eligible_grad_years: list[int] = Field(description="Graduation years accepted; empty if not stated.")
    visa_sponsorship: Literal["yes", "no", "unknown"]
    compensation: str = Field(description="Pay as written in the posting; empty string if not stated.")


class Skill(BaseModel):
    name: str
    evidence: str = Field(description="A short phrase copied word for word from the resume that shows this skill.")


class Profile(BaseModel):
    name: str
    headline: str = Field(description="One line, e.g. 'Final-year CSE student, backend and ML projects'.")
    seniority: Literal["student", "fresher", "junior", "mid", "senior"]
    years_experience: float
    grad_year: int = Field(description="Graduation year; 0 if unknown.")
    skills: list[Skill]
    roles_suggested: list[str] = Field(description="Job titles this person fits now.")
    locations: list[str] = Field(description="Cities where they live or say they want to work.")
    summary: str


class Reason(BaseModel):
    claim: str = Field(description="Why this job fits, in one short line.")
    resume_evidence: str = Field(description="Words copied exactly from the resume that back the claim.")


class JobVerdict(BaseModel):
    job_id: int
    fit_score: int = Field(description="0-10.")
    reasons: list[Reason]
    missing: list[str] = Field(description="Required things the resume lacks, or facts the user should check.")


class Verdicts(BaseModel):
    verdicts: list[JobVerdict]


class Prefs(BaseModel):
    """What the user wants and will never take. Edited by the chat agent."""

    roles_wanted: list[str] = Field(default=[], description="Job titles or areas the user wants.")
    locations: list[str] = Field(default=[], description="Acceptable cities; empty means anywhere.")
    work_modes: list[Literal["remote", "hybrid", "onsite"]] = Field(default=[], description="Acceptable work modes; empty means any.")
    internship_only: bool = Field(default=False, description="Only internships.")
    no_internships: bool = Field(default=False, description="Never internships (full-time only).")
    exclude_companies: list[str] = Field(default=[], description="Companies to never show.")
    exclude_industries: list[str] = Field(default=[], description="Industries to never show, e.g. fintech.")
    exclude_keywords: list[str] = Field(default=[], description="Words that rule a job out when in its title, e.g. sales.")
    notes: str = Field(default="", description="Anything else worth remembering about what they want.")
