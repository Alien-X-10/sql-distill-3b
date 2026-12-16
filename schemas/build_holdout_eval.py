"""Build and verify the 300-case holdout benchmark ``schemas/holdout_eval.jsonl``.

Covers all 5 holdout databases in ``schemas/test_dbs/`` with 60 cases per DB:
- 12 ``simple_filter``
- 18 ``multi_join_agg``
- 18 ``cte_date_window``
- 7 ``unanswerable_missing_col``
- 5 ``unanswerable_ambiguous``

Asserts at build time that all 240 answerable queries execute cleanly in
SQLite read-only mode (``?mode=ro``) and return 1-2,000 rows, and that all
60 unanswerable cases have ``sql: null``.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

EXPECTED_STRATA_COUNTS: dict[str, int] = {
    "simple_filter": 12,
    "multi_join_agg": 18,
    "cte_date_window": 18,
    "unanswerable_missing_col": 7,
    "unanswerable_ambiguous": 5,
}

# Each entry: (stratum, question, reasoning, sql_or_none)
CaseTuple = tuple[str, str, str, str | None]

HOLDOUT_CASES: dict[str, list[CaseTuple]] = {
    "pharma_clinical_trials": [
        # --- simple_filter (12) ---
        (
            "simple_filter",
            "List all Phase III trials that are currently active, ordered by start date.",
            "Filter the trials table on phase = 'Phase III' and status = 'active', returning trial identifiers and compound names sorted chronologically.",
            "SELECT trial_id, protocol_code, compound_name, therapeutic_area, start_date FROM trials WHERE phase = 'Phase III' AND status = 'active' ORDER BY start_date ASC;",
        ),
        (
            "simple_filter",
            "Find trial sites located in Germany or Japan activated in 2024.",
            "Filter trial_sites for country IN ('Germany', 'Japan') and activated_date starting in 2024.",
            "SELECT site_id, site_code, institution_name, country, activated_date FROM trial_sites WHERE country IN ('Germany', 'Japan') AND activated_date >= '2024-01-01' ORDER BY activated_date;",
        ),
        (
            "simple_filter",
            "Which participants are aged 65 or older and assigned to the treatment_high arm?",
            "Query participants with age >= 65 and arm_group = 'treatment_high'.",
            "SELECT participant_id, site_id, trial_id, age, sex, enrolled_date FROM participants WHERE age >= 65 AND arm_group = 'treatment_high' ORDER BY age DESC, participant_id;",
        ),
        (
            "simple_filter",
            "Show the 25 lab visits with the highest systolic blood pressure readings.",
            "Select from lab_visits ordered descending by systolic_bp with a limit of 25 rows.",
            "SELECT visit_id, participant_id, visit_week, visit_date, systolic_bp, biomarker_score FROM lab_visits ORDER BY systolic_bp DESC, visit_id LIMIT 25;",
        ),
        (
            "simple_filter",
            "Retrieve all unresolved serious adverse events with severity grade 3 or higher.",
            "Filter adverse_events where serious_flag = 1, resolved = 0, and severity_grade >= 3.",
            "SELECT ae_id, participant_id, reported_date, event_term, severity_grade FROM adverse_events WHERE serious_flag = 1 AND resolved = 0 AND severity_grade >= 3 ORDER BY reported_date DESC;",
        ),
        (
            "simple_filter",
            "List Oncology or Immunology trials that started in 2023.",
            "Filter trials by therapeutic_area IN ('Oncology', 'Immunology') and start_date between 2023-01-01 and 2023-12-31.",
            "SELECT trial_id, protocol_code, compound_name, therapeutic_area, phase, start_date FROM trials WHERE therapeutic_area IN ('Oncology', 'Immunology') AND start_date BETWEEN '2023-01-01' AND '2023-12-31' ORDER BY start_date;",
        ),
        (
            "simple_filter",
            "Find participants who dropped out while enrolled in the placebo arm.",
            "Filter participants where dropout_flag = 1 and arm_group = 'placebo'.",
            "SELECT participant_id, trial_id, site_id, age, sex, enrolled_date FROM participants WHERE dropout_flag = 1 AND arm_group = 'placebo' ORDER BY enrolled_date;",
        ),
        (
            "simple_filter",
            "Show week 24 lab visits where adherence percentage fell below 75%.",
            "Filter lab_visits for visit_week = 24 and adherence_pct < 75.0.",
            "SELECT visit_id, participant_id, visit_date, adherence_pct, biomarker_score FROM lab_visits WHERE visit_week = 24 AND adherence_pct < 75.0 ORDER BY adherence_pct ASC;",
        ),
        (
            "simple_filter",
            "Count how many trials exist in each therapeutic area and status.",
            "Group trials by therapeutic_area and status and count rows.",
            "SELECT therapeutic_area, status, COUNT(*) AS trial_count FROM trials GROUP BY therapeutic_area, status ORDER BY therapeutic_area, trial_count DESC;",
        ),
        (
            "simple_filter",
            "List adverse events reported in 2024 for Hypertension or Dizziness.",
            "Filter adverse_events on event_term IN ('Hypertension', 'Dizziness') and reported_date during 2024.",
            "SELECT ae_id, participant_id, reported_date, event_term, severity_grade, resolved FROM adverse_events WHERE event_term IN ('Hypertension', 'Dizziness') AND reported_date BETWEEN '2024-01-01' AND '2024-12-31' ORDER BY reported_date;",
        ),
        (
            "simple_filter",
            "Find the 15 earliest activated trial sites in the USA or Canada.",
            "Filter trial_sites for country IN ('USA', 'Canada') ordered by activated_date ascending limited to 15.",
            "SELECT site_id, site_code, institution_name, country, principal_investigator, activated_date FROM trial_sites WHERE country IN ('USA', 'Canada') ORDER BY activated_date ASC LIMIT 15;",
        ),
        (
            "simple_filter",
            "Show lab visits with biomarker scores above 90 and adherence at least 95%.",
            "Filter lab_visits with biomarker_score > 90.0 and adherence_pct >= 95.0.",
            "SELECT visit_id, participant_id, visit_week, visit_date, biomarker_score, adherence_pct FROM lab_visits WHERE biomarker_score > 90.0 AND adherence_pct >= 95.0 ORDER BY biomarker_score DESC;",
        ),
        # --- multi_join_agg (18) ---
        (
            "multi_join_agg",
            "Calculate the participant count and dropout rate by trial therapeutic area and arm group.",
            "Join participants with trials on trial_id, group by therapeutic_area and arm_group, and compute total participants and dropout rate.",
            "SELECT t.therapeutic_area, p.arm_group, COUNT(*) AS total_participants, ROUND(100.0 * AVG(p.dropout_flag), 2) AS dropout_pct FROM participants p JOIN trials t ON p.trial_id = t.trial_id GROUP BY t.therapeutic_area, p.arm_group ORDER BY t.therapeutic_area, p.arm_group;",
        ),
        (
            "multi_join_agg",
            "List each country's trial sites alongside total enrolled participants and average participant age.",
            "Join trial_sites to participants on site_id and aggregate counts and mean age by country.",
            "SELECT s.country, COUNT(DISTINCT s.site_id) AS site_count, COUNT(p.participant_id) AS participant_count, ROUND(AVG(p.age), 1) AS avg_age FROM trial_sites s JOIN participants p ON s.site_id = p.site_id GROUP BY s.country ORDER BY participant_count DESC;",
        ),
        (
            "multi_join_agg",
            "Compute average biomarker score and average adherence by trial phase and visit week.",
            "Join lab_visits to participants and trials, grouping by phase and visit_week.",
            "SELECT t.phase, lv.visit_week, COUNT(*) AS visit_count, ROUND(AVG(lv.biomarker_score), 2) AS avg_biomarker, ROUND(AVG(lv.adherence_pct), 2) AS avg_adherence FROM lab_visits lv JOIN participants p ON lv.participant_id = p.participant_id JOIN trials t ON p.trial_id = t.trial_id GROUP BY t.phase, lv.visit_week ORDER BY t.phase, lv.visit_week;",
        ),
        (
            "multi_join_agg",
            "Which 15 trial sites have recorded the most serious adverse events?",
            "Join trial_sites, participants, and adverse_events filtering serious_flag = 1, grouped by site.",
            "SELECT s.site_id, s.site_code, s.country, COUNT(ae.ae_id) AS serious_ae_count FROM trial_sites s JOIN participants p ON s.site_id = p.site_id JOIN adverse_events ae ON p.participant_id = ae.participant_id WHERE ae.serious_flag = 1 GROUP BY s.site_id, s.site_code, s.country ORDER BY serious_ae_count DESC, s.site_id LIMIT 15;",
        ),
        (
            "multi_join_agg",
            "Compare mean systolic blood pressure across arm groups for each therapeutic area.",
            "Join lab_visits, participants, and trials, grouping by therapeutic_area and arm_group.",
            "SELECT t.therapeutic_area, p.arm_group, COUNT(lv.visit_id) AS visits, ROUND(AVG(lv.systolic_bp), 1) AS mean_systolic_bp FROM lab_visits lv JOIN participants p ON lv.participant_id = p.participant_id JOIN trials t ON p.trial_id = t.trial_id GROUP BY t.therapeutic_area, p.arm_group ORDER BY t.therapeutic_area, mean_systolic_bp DESC;",
        ),
        (
            "multi_join_agg",
            "Find trials with at least 3 participants that have experienced one or more adverse events.",
            "Join trials, participants, and adverse_events, group by trial, and filter HAVING COUNT(DISTINCT p.participant_id) >= 3.",
            "SELECT t.trial_id, t.protocol_code, t.compound_name, COUNT(DISTINCT p.participant_id) AS affected_participants, COUNT(ae.ae_id) AS total_aes FROM trials t JOIN participants p ON t.trial_id = p.trial_id JOIN adverse_events ae ON p.participant_id = ae.participant_id GROUP BY t.trial_id, t.protocol_code, t.compound_name HAVING COUNT(DISTINCT p.participant_id) >= 3 ORDER BY total_aes DESC;",
        ),
        (
            "multi_join_agg",
            "Summarize adverse event terms and average severity grade by participant sex and arm group.",
            "Join adverse_events and participants, grouping by event_term, sex, and arm_group.",
            "SELECT ae.event_term, p.sex, p.arm_group, COUNT(*) AS ae_count, ROUND(AVG(ae.severity_grade), 2) AS avg_severity FROM adverse_events ae JOIN participants p ON ae.participant_id = p.participant_id GROUP BY ae.event_term, p.sex, p.arm_group ORDER BY ae_count DESC LIMIT 50;",
        ),
        (
            "multi_join_agg",
            "Show principal investigators whose sites enrolled at least 3 participants, with dropout counts.",
            "Join trial_sites and participants, group by site_id and principal_investigator, filter HAVING COUNT(*) >= 3.",
            "SELECT s.site_code, s.principal_investigator, s.country, COUNT(p.participant_id) AS enrolled, SUM(p.dropout_flag) AS dropouts FROM trial_sites s JOIN participants p ON s.site_id = p.site_id GROUP BY s.site_id, s.site_code, s.principal_investigator, s.country HAVING COUNT(p.participant_id) >= 3 ORDER BY enrolled DESC;",
        ),
        (
            "multi_join_agg",
            "Get average biomarker score at week 12 for each compound in active or completed trials.",
            "Join trials, participants, and lab_visits where visit_week = 12 and trial status IN ('active', 'completed').",
            "SELECT t.compound_name, t.phase, COUNT(lv.visit_id) AS week12_visits, ROUND(AVG(lv.biomarker_score), 2) AS avg_biomarker FROM trials t JOIN participants p ON t.trial_id = p.trial_id JOIN lab_visits lv ON p.participant_id = lv.participant_id WHERE lv.visit_week = 12 AND t.status IN ('active', 'completed') GROUP BY t.trial_id, t.compound_name, t.phase ORDER BY avg_biomarker DESC;",
        ),
        (
            "multi_join_agg",
            "Find participants who had both a serious adverse event and at least 2 lab visits.",
            "Join participants with adverse_events and lab_visits, filtering serious_flag = 1 and grouping with HAVING COUNT(DISTINCT lv.visit_id) >= 2.",
            "SELECT p.participant_id, p.arm_group, p.age, COUNT(DISTINCT lv.visit_id) AS lab_visit_count, COUNT(DISTINCT ae.ae_id) AS serious_ae_count FROM participants p JOIN adverse_events ae ON p.participant_id = ae.participant_id JOIN lab_visits lv ON p.participant_id = lv.participant_id WHERE ae.serious_flag = 1 GROUP BY p.participant_id, p.arm_group, p.age HAVING COUNT(DISTINCT lv.visit_id) >= 2 ORDER BY lab_visit_count DESC;",
        ),
        (
            "multi_join_agg",
            "Report unresolved adverse event counts across each trial therapeutic area and phase.",
            "Join adverse_events, participants, and trials where resolved = 0 and aggregate by therapeutic_area and phase.",
            "SELECT t.therapeutic_area, t.phase, COUNT(ae.ae_id) AS unresolved_aes, MAX(ae.severity_grade) AS max_grade FROM adverse_events ae JOIN participants p ON ae.participant_id = p.participant_id JOIN trials t ON p.trial_id = t.trial_id WHERE ae.resolved = 0 GROUP BY t.therapeutic_area, t.phase ORDER BY unresolved_aes DESC;",
        ),
        (
            "multi_join_agg",
            "Compute lab visit counts and mean adherence by site country for participants who did not drop out.",
            "Join trial_sites, participants (dropout_flag = 0), and lab_visits, grouped by country.",
            "SELECT s.country, COUNT(DISTINCT p.participant_id) AS retained_participants, COUNT(lv.visit_id) AS total_visits, ROUND(AVG(lv.adherence_pct), 2) AS avg_adherence FROM trial_sites s JOIN participants p ON s.site_id = p.site_id JOIN lab_visits lv ON p.participant_id = lv.participant_id WHERE p.dropout_flag = 0 GROUP BY s.country ORDER BY avg_adherence DESC;",
        ),
        (
            "multi_join_agg",
            "Identify compounds that have enrolled participants across at least 2 different countries.",
            "Join trials, participants, and trial_sites, group by compound_name, and apply HAVING COUNT(DISTINCT s.country) >= 2.",
            "SELECT t.compound_name, t.protocol_code, COUNT(DISTINCT s.country) AS country_count, COUNT(p.participant_id) AS participants FROM trials t JOIN participants p ON t.trial_id = p.trial_id JOIN trial_sites s ON p.site_id = s.site_id GROUP BY t.trial_id, t.compound_name, t.protocol_code HAVING COUNT(DISTINCT s.country) >= 2 ORDER BY country_count DESC, participants DESC;",
        ),
        (
            "multi_join_agg",
            "Compare average biomarker score for participants with adverse events versus those without.",
            "Left join participants to adverse_events and join lab_visits, grouping by whether any adverse event exists.",
            "SELECT CASE WHEN ae_counts.ae_total > 0 THEN 'with_ae' ELSE 'no_ae' END AS ae_cohort, COUNT(DISTINCT p.participant_id) AS participants, ROUND(AVG(lv.biomarker_score), 2) AS avg_biomarker FROM participants p JOIN lab_visits lv ON p.participant_id = lv.participant_id LEFT JOIN (SELECT participant_id, COUNT(*) AS ae_total FROM adverse_events GROUP BY participant_id) ae_counts ON p.participant_id = ae_counts.participant_id GROUP BY ae_cohort;",
        ),
        (
            "multi_join_agg",
            "Show top 20 participants by total number of recorded lab visits along with their trial protocol.",
            "Join participants, trials, and lab_visits, grouping by participant and protocol code.",
            "SELECT p.participant_id, t.protocol_code, p.arm_group, COUNT(lv.visit_id) AS visit_count, ROUND(AVG(lv.adherence_pct), 1) AS avg_adherence FROM participants p JOIN trials t ON p.trial_id = t.trial_id JOIN lab_visits lv ON p.participant_id = lv.participant_id GROUP BY p.participant_id, t.protocol_code, p.arm_group ORDER BY visit_count DESC, avg_adherence DESC LIMIT 20;",
        ),
        (
            "multi_join_agg",
            "Count adverse events by country and event term where severity grade is 2 or higher.",
            "Join trial_sites, participants, and adverse_events filtering severity_grade >= 2.",
            "SELECT s.country, ae.event_term, COUNT(*) AS event_count FROM trial_sites s JOIN participants p ON s.site_id = p.site_id JOIN adverse_events ae ON p.participant_id = ae.participant_id WHERE ae.severity_grade >= 2 GROUP BY s.country, ae.event_term ORDER BY s.country, event_count DESC;",
        ),
        (
            "multi_join_agg",
            "Find active trials and their average participant biomarker score and systolic BP.",
            "Join trials, participants, and lab_visits where t.status = 'active', grouped by trial.",
            "SELECT t.trial_id, t.protocol_code, t.therapeutic_area, ROUND(AVG(lv.biomarker_score), 2) AS avg_biomarker, ROUND(AVG(lv.systolic_bp), 1) AS avg_bp FROM trials t JOIN participants p ON t.trial_id = p.trial_id JOIN lab_visits lv ON p.participant_id = lv.participant_id WHERE t.status = 'active' GROUP BY t.trial_id, t.protocol_code, t.therapeutic_area ORDER BY avg_biomarker DESC;",
        ),
        (
            "multi_join_agg",
            "Summarize participant enrollment counts by age bracket and trial status.",
            "Join participants with trials and group by CASE-derived age bracket and trial status.",
            "SELECT CASE WHEN p.age < 35 THEN 'under_35' WHEN p.age < 55 THEN '35_to_54' ELSE '55_plus' END AS age_bracket, t.status, COUNT(*) AS participant_count FROM participants p JOIN trials t ON p.trial_id = t.trial_id GROUP BY age_bracket, t.status ORDER BY age_bracket, participant_count DESC;",
        ),
        # --- cte_date_window (18) ---
        (
            "cte_date_window",
            "Compute monthly participant enrollments and a running cumulative enrollment total over time.",
            "Use a CTE aggregating enrollments by YYYY-MM via strftime, then apply SUM() OVER (ORDER BY month).",
            "WITH monthly_enroll AS (SELECT strftime('%Y-%m', enrolled_date) AS enroll_month, COUNT(*) AS new_participants FROM participants GROUP BY enroll_month) SELECT enroll_month, new_participants, SUM(new_participants) OVER (ORDER BY enroll_month) AS cumulative_participants FROM monthly_enroll ORDER BY enroll_month;",
        ),
        (
            "cte_date_window",
            "Rank therapeutic areas within each trial phase by average biomarker score.",
            "Aggregate biomarker score per phase and therapeutic area in a CTE, then apply RANK() OVER (PARTITION BY phase ORDER BY avg_biomarker DESC).",
            "WITH area_scores AS (SELECT t.phase, t.therapeutic_area, ROUND(AVG(lv.biomarker_score), 2) AS avg_biomarker FROM trials t JOIN participants p ON t.trial_id = p.trial_id JOIN lab_visits lv ON p.participant_id = lv.participant_id GROUP BY t.phase, t.therapeutic_area) SELECT phase, therapeutic_area, avg_biomarker, RANK() OVER (PARTITION BY phase ORDER BY avg_biomarker DESC) AS phase_rank FROM area_scores ORDER BY phase, phase_rank;",
        ),
        (
            "cte_date_window",
            "For each participant with multiple lab visits, compute the biomarker change from their previous visit.",
            "Use LAG(biomarker_score) OVER (PARTITION BY participant_id ORDER BY visit_week, visit_date) in a CTE and filter non-null deltas.",
            "WITH visit_deltas AS (SELECT participant_id, visit_week, visit_date, biomarker_score, LAG(biomarker_score) OVER (PARTITION BY participant_id ORDER BY visit_week, visit_date) AS prev_biomarker FROM lab_visits) SELECT participant_id, visit_week, visit_date, biomarker_score, prev_biomarker, ROUND(biomarker_score - prev_biomarker, 2) AS delta_score FROM visit_deltas WHERE prev_biomarker IS NOT NULL ORDER BY participant_id, visit_week LIMIT 200;",
        ),
        (
            "cte_date_window",
            "Find the top 2 countries by participant enrollment within each therapeutic area.",
            "Aggregate enrollments by therapeutic_area and country in a CTE, assign ROW_NUMBER() per therapeutic_area, and filter row_num <= 2.",
            "WITH country_counts AS (SELECT t.therapeutic_area, s.country, COUNT(p.participant_id) AS enrolled FROM participants p JOIN trials t ON p.trial_id = t.trial_id JOIN trial_sites s ON p.site_id = s.site_id GROUP BY t.therapeutic_area, s.country), ranked AS (SELECT therapeutic_area, country, enrolled, ROW_NUMBER() OVER (PARTITION BY therapeutic_area ORDER BY enrolled DESC, country) AS rn FROM country_counts) SELECT therapeutic_area, country, enrolled, rn FROM ranked WHERE rn <= 2 ORDER BY therapeutic_area, rn;",
        ),
        (
            "cte_date_window",
            "Calculate days from trial start date to participant enrollment and rank fastest-enrolling participants per trial.",
            "Use julianday(enrolled_date) - julianday(start_date) inside a CTE and DENSE_RANK() per trial.",
            "WITH enroll_lag AS (SELECT p.participant_id, t.protocol_code, CAST(julianday(p.enrolled_date) - julianday(t.start_date) AS INTEGER) AS days_since_start FROM participants p JOIN trials t ON p.trial_id = t.trial_id) SELECT participant_id, protocol_code, days_since_start, DENSE_RANK() OVER (PARTITION BY protocol_code ORDER BY days_since_start ASC) AS speed_rank FROM enroll_lag ORDER BY protocol_code, speed_rank LIMIT 150;",
        ),
        (
            "cte_date_window",
            "Show quarterly adverse event counts and percentage share of total adverse events per quarter.",
            "Group adverse events by year-quarter using strftime and compute total via SUM() OVER ().",
            "WITH qtr_ae AS (SELECT strftime('%Y', reported_date) || '-Q' || ((CAST(strftime('%m', reported_date) AS INTEGER) + 2) / 3) AS quarter, COUNT(*) AS ae_count FROM adverse_events GROUP BY quarter) SELECT quarter, ae_count, ROUND(100.0 * ae_count / SUM(ae_count) OVER (), 2) AS share_pct FROM qtr_ae ORDER BY quarter;",
        ),
        (
            "cte_date_window",
            "Compute a 3-month moving average of monthly lab visits.",
            "Aggregate lab_visits by YYYY-MM in a CTE, then compute AVG(visit_count) OVER (ORDER BY visit_month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW).",
            "WITH monthly_visits AS (SELECT strftime('%Y-%m', visit_date) AS visit_month, COUNT(*) AS visit_count FROM lab_visits GROUP BY visit_month) SELECT visit_month, visit_count, ROUND(AVG(visit_count) OVER (ORDER BY visit_month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 1) AS moving_avg_3m FROM monthly_visits ORDER BY visit_month;",
        ),
        (
            "cte_date_window",
            "Identify the most recent adverse event recorded for each participant who experienced one.",
            "Partition adverse_events by participant_id ordered by reported_date DESC, ae_id DESC using ROW_NUMBER() and keep rn = 1.",
            "WITH ranked_ae AS (SELECT ae_id, participant_id, reported_date, event_term, severity_grade, ROW_NUMBER() OVER (PARTITION BY participant_id ORDER BY reported_date DESC, ae_id DESC) AS rn FROM adverse_events) SELECT ae_id, participant_id, reported_date, event_term, severity_grade FROM ranked_ae WHERE rn = 1 ORDER BY reported_date DESC;",
        ),
        (
            "cte_date_window",
            "Compare each arm group's average adherence against the overall study average adherence.",
            "Compute per-arm mean adherence in a CTE and overall average via AVG() OVER ().",
            "WITH arm_adh AS (SELECT p.arm_group, ROUND(AVG(lv.adherence_pct), 2) AS arm_avg_adherence FROM participants p JOIN lab_visits lv ON p.participant_id = lv.participant_id GROUP BY p.arm_group) SELECT arm_group, arm_avg_adherence, ROUND(AVG(arm_avg_adherence) OVER (), 2) AS overall_mean, ROUND(arm_avg_adherence - AVG(arm_avg_adherence) OVER (), 2) AS diff_from_mean FROM arm_adh ORDER BY arm_avg_adherence DESC;",
        ),
        (
            "cte_date_window",
            "List sites whose dropout rate exceeds the average site dropout rate.",
            "Aggregate dropout rate per site in a CTE, compute average rate with a window or second CTE, and filter above average.",
            "WITH site_rates AS (SELECT s.site_id, s.site_code, s.country, COUNT(p.participant_id) AS n_part, AVG(p.dropout_flag) AS dropout_rate FROM trial_sites s JOIN participants p ON s.site_id = p.site_id GROUP BY s.site_id, s.site_code, s.country), with_avg AS (SELECT site_id, site_code, country, n_part, ROUND(100.0 * dropout_rate, 2) AS dropout_pct, AVG(dropout_rate) OVER () AS avg_rate, dropout_rate FROM site_rates) SELECT site_id, site_code, country, n_part, dropout_pct FROM with_avg WHERE dropout_rate > avg_rate ORDER BY dropout_pct DESC;",
        ),
        (
            "cte_date_window",
            "Compute month-over-month change in adverse event reports during 2024.",
            "Aggregate 2024 adverse_events by month in a CTE and compare with LAG(ae_count) OVER (ORDER BY ae_month).",
            "WITH monthly_ae AS (SELECT strftime('%Y-%m', reported_date) AS ae_month, COUNT(*) AS ae_count FROM adverse_events WHERE reported_date BETWEEN '2024-01-01' AND '2024-12-31' GROUP BY ae_month) SELECT ae_month, ae_count, LAG(ae_count) OVER (ORDER BY ae_month) AS prev_month_count, ae_count - LAG(ae_count) OVER (ORDER BY ae_month) AS mom_change FROM monthly_ae ORDER BY ae_month;",
        ),
        (
            "cte_date_window",
            "Find participants whose week-24 biomarker score was in the top quartile of week-24 visits.",
            "Filter week 24 in a CTE, compute NTILE(4) OVER (ORDER BY biomarker_score DESC), and select quartile = 1.",
            "WITH w24 AS (SELECT participant_id, visit_date, biomarker_score, NTILE(4) OVER (ORDER BY biomarker_score DESC) AS quartile FROM lab_visits WHERE visit_week = 24) SELECT participant_id, visit_date, biomarker_score FROM w24 WHERE quartile = 1 ORDER BY biomarker_score DESC;",
        ),
        (
            "cte_date_window",
            "Track cumulative serious adverse events per therapeutic area ordered by reported date.",
            "Join adverse_events, participants, and trials for serious_flag = 1 in a CTE and compute running COUNT() OVER (PARTITION BY therapeutic_area ORDER BY reported_date, ae_id).",
            "WITH serious_ae AS (SELECT ae.ae_id, t.therapeutic_area, ae.reported_date, ae.event_term FROM adverse_events ae JOIN participants p ON ae.participant_id = p.participant_id JOIN trials t ON p.trial_id = t.trial_id WHERE ae.serious_flag = 1) SELECT ae_id, therapeutic_area, reported_date, event_term, COUNT(*) OVER (PARTITION BY therapeutic_area ORDER BY reported_date, ae_id) AS running_serious_count FROM serious_ae ORDER BY therapeutic_area, reported_date, ae_id;",
        ),
        (
            "cte_date_window",
            "Calculate average days between participant enrollment and their first adverse event per event term.",
            "Compute days elapsed via julianday in a CTE and average by event_term.",
            "WITH first_ae AS (SELECT ae.participant_id, ae.event_term, julianday(ae.reported_date) - julianday(p.enrolled_date) AS days_to_ae, ROW_NUMBER() OVER (PARTITION BY ae.participant_id ORDER BY ae.reported_date ASC, ae.ae_id ASC) AS rn FROM adverse_events ae JOIN participants p ON ae.participant_id = p.participant_id) SELECT event_term, COUNT(*) AS cases, ROUND(AVG(days_to_ae), 1) AS avg_days_to_onset FROM first_ae WHERE rn = 1 GROUP BY event_term ORDER BY avg_days_to_onset;",
        ),
        (
            "cte_date_window",
            "Rank trials within each therapeutic area by total lab visits recorded.",
            "Count lab visits per trial in a CTE and rank within therapeutic_area.",
            "WITH trial_visits AS (SELECT t.trial_id, t.protocol_code, t.therapeutic_area, COUNT(lv.visit_id) AS total_visits FROM trials t JOIN participants p ON t.trial_id = p.trial_id JOIN lab_visits lv ON p.participant_id = lv.participant_id GROUP BY t.trial_id, t.protocol_code, t.therapeutic_area) SELECT protocol_code, therapeutic_area, total_visits, RANK() OVER (PARTITION BY therapeutic_area ORDER BY total_visits DESC) AS visit_rank FROM trial_visits ORDER BY therapeutic_area, visit_rank LIMIT 100;",
        ),
        (
            "cte_date_window",
            "Show monthly mean systolic blood pressure for 2024 and its deviation from the 2024 yearly mean.",
            "Aggregate 2024 lab_visits by month in a CTE, then compute AVG(mean_bp) OVER () and the difference.",
            "WITH m_bp AS (SELECT strftime('%Y-%m', visit_date) AS visit_month, ROUND(AVG(systolic_bp), 2) AS mean_bp FROM lab_visits WHERE visit_date BETWEEN '2024-01-01' AND '2024-12-31' GROUP BY visit_month) SELECT visit_month, mean_bp, ROUND(AVG(mean_bp) OVER (), 2) AS annual_mean_bp, ROUND(mean_bp - AVG(mean_bp) OVER (), 2) AS delta_bp FROM m_bp ORDER BY visit_month;",
        ),
        (
            "cte_date_window",
            "Find the peak biomarker score for each participant and rank participants within each arm group.",
            "Aggregate MAX(biomarker_score) per participant and arm_group in a CTE, then rank within arm_group using DENSE_RANK().",
            "WITH best_visit AS (SELECT p.participant_id, p.arm_group, MAX(lv.biomarker_score) AS peak_biomarker FROM participants p JOIN lab_visits lv ON p.participant_id = lv.participant_id GROUP BY p.participant_id, p.arm_group) SELECT participant_id, arm_group, peak_biomarker, DENSE_RANK() OVER (PARTITION BY arm_group ORDER BY peak_biomarker DESC) AS arm_rank FROM best_visit ORDER BY arm_group, arm_rank LIMIT 120;",
        ),
        (
            "cte_date_window",
            "Aggregate site activations by year and quarter alongside a running total of activated sites.",
            "Group trial_sites by activation quarter in a CTE and sum cumulatively via window SUM().",
            "WITH q_act AS (SELECT strftime('%Y', activated_date) || '-Q' || ((CAST(strftime('%m', activated_date) AS INTEGER) + 2) / 3) AS act_quarter, COUNT(*) AS sites_activated FROM trial_sites GROUP BY act_quarter) SELECT act_quarter, sites_activated, SUM(sites_activated) OVER (ORDER BY act_quarter) AS cumulative_sites FROM q_act ORDER BY act_quarter;",
        ),
        # --- unanswerable_missing_col (7) ---
        (
            "unanswerable_missing_col",
            "What is the total clinical trial budget spent per compound in 2024?",
            "Unanswerable: neither trials nor trial_sites contains any budget, cost, or financial expenditure column.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "List participants who have a BRCA1 genetic mutation and experienced adverse events.",
            "Unanswerable: the participants and lab_visits tables store age, sex, arm_group, biomarker_score, and systolic_bp, with no genetic marker or BRCA1 column.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "Show the FDA approval date for each completed Phase III trial.",
            "Unanswerable: the trials table has start_date and status, but no regulatory or FDA approval date column exists.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "What is the average patient body weight in kilograms across treatment arms?",
            "Unanswerable: participants and lab_visits do not include weight, BMI, or height columns.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "Find which pharmaceutical sponsor company funded the most trials.",
            "Unanswerable: there is no sponsor or funding organization column or table in the clinical trials schema.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "Compare hospital readmission counts for participants with serious adverse events.",
            "Unanswerable: adverse_events tracks event_term, severity_grade, serious_flag, and resolved, but no readmission status or hospitalization record exists.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "What dosage in milligrams was administered to participants in the treatment_high arm?",
            "Unanswerable: participants records arm_group as a text label ('treatment_high', 'treatment_low', 'placebo'), and no numeric dosage_mg column exists.",
            None,
        ),
        # --- unanswerable_ambiguous (5) ---
        (
            "unanswerable_ambiguous",
            "Which trial sites are performing poorly and should be audited?",
            "Ambiguous: 'performing poorly' is undefined in the schema — it could refer to high dropout_flag rate, low adherence_pct, high serious_flag adverse events, or low participant count.",
            None,
        ),
        (
            "unanswerable_ambiguous",
            "Show all healthy participants from our active trials.",
            "Ambiguous: 'healthy' lacks an explicit schema threshold on biomarker_score, systolic_bp, or absence of adverse_events.",
            None,
        ),
        (
            "unanswerable_ambiguous",
            "List the best compounds currently in development.",
            "Ambiguous: 'best' has no defined metric or cutoff (e.g., highest biomarker_score, lowest adverse event rate, lowest dropout rate, or furthest trial phase).",
            None,
        ),
        (
            "unanswerable_ambiguous",
            "Identify risky patients who need immediate follow-up.",
            "Ambiguous: 'risky' is underspecified because no threshold on systolic_bp, severity_grade, serious_flag, or adherence_pct is given.",
            None,
        ),
        (
            "unanswerable_ambiguous",
            "Find recent underperforming trials.",
            "Ambiguous: both 'recent' (no cutoff date window) and 'underperforming' (dropout rate vs. enrollment volume vs. adverse events) are undefined.",
            None,
        ),
    ],
    "agritech_farm_ops": [
        # --- simple_filter (12) ---
        (
            "simple_filter",
            "List all farms using drip irrigation in the Central Valley or Pacific NW regions.",
            "Filter farms on irrigation_system = 'drip' and region IN ('Central Valley', 'Pacific NW').",
            "SELECT farm_id, farm_name, region, total_hectares, soil_type FROM farms WHERE irrigation_system = 'drip' AND region IN ('Central Valley', 'Pacific NW') ORDER BY total_hectares DESC;",
        ),
        (
            "simple_filter",
            "Show fields planted with Sweet Corn or Tomato larger than 30 hectares.",
            "Filter fields on crop_variety IN ('Sweet Corn', 'Tomato') and hectares > 30.0.",
            "SELECT field_id, farm_id, field_code, crop_variety, hectares, planting_date FROM fields WHERE crop_variety IN ('Sweet Corn', 'Tomato') AND hectares > 30.0 ORDER BY hectares DESC;",
        ),
        (
            "simple_filter",
            "Find all offline or low-battery sensors installed before 2024-06-01.",
            "Filter sensors by status IN ('offline', 'low_battery') and installed_date < '2024-06-01'.",
            "SELECT sensor_id, field_id, sensor_model, battery_pct, status, installed_date FROM sensors WHERE status IN ('offline', 'low_battery') AND installed_date < '2024-06-01' ORDER BY battery_pct ASC;",
        ),
        (
            "simple_filter",
            "Retrieve the 30 soil telemetry records with the lowest moisture percentages.",
            "Order soil_telemetry ascending by moisture_pct with LIMIT 30.",
            "SELECT telemetry_id, sensor_id, recorded_ts, moisture_pct, nitrogen_ppm, soil_temp_c FROM soil_telemetry ORDER BY moisture_pct ASC, telemetry_id LIMIT 30;",
        ),
        (
            "simple_filter",
            "List Grade A harvests yielding more than 30,000 kg.",
            "Filter harvest_yields where grade = 'Grade A' and yield_kg > 30000.",
            "SELECT harvest_id, field_id, harvest_date, yield_kg, water_used_m3 FROM harvest_yields WHERE grade = 'Grade A' AND yield_kg > 30000 ORDER BY yield_kg DESC;",
        ),
        (
            "simple_filter",
            "Count farms grouped by soil type and irrigation system.",
            "Group farms by soil_type and irrigation_system and count rows.",
            "SELECT soil_type, irrigation_system, COUNT(*) AS farm_count FROM farms GROUP BY soil_type, irrigation_system ORDER BY farm_count DESC;",
        ),
        (
            "simple_filter",
            "Show sensors with battery percentage strictly under 25%.",
            "Filter sensors where battery_pct < 25.0.",
            "SELECT sensor_id, field_id, sensor_model, battery_pct, status FROM sensors WHERE battery_pct < 25.0 ORDER BY battery_pct ASC;",
        ),
        (
            "simple_filter",
            "Find fields located above 700 meters elevation.",
            "Filter fields on elevation_m > 700.",
            "SELECT field_id, farm_id, field_code, crop_variety, elevation_m FROM fields WHERE elevation_m > 700 ORDER BY elevation_m DESC;",
        ),
        (
            "simple_filter",
            "List soil telemetry readings recorded in July 2024 where soil temperature exceeded 28 C.",
            "Filter soil_telemetry for recorded_ts in July 2024 and soil_temp_c > 28.0.",
            "SELECT telemetry_id, sensor_id, recorded_ts, soil_temp_c, moisture_pct FROM soil_telemetry WHERE recorded_ts BETWEEN '2024-07-01 00:00:00' AND '2024-07-31 23:59:59' AND soil_temp_c > 28.0 ORDER BY soil_temp_c DESC;",
        ),
        (
            "simple_filter",
            "Show harvests where water usage exceeded 7,500 cubic meters.",
            "Filter harvest_yields for water_used_m3 > 7500.",
            "SELECT harvest_id, field_id, harvest_date, yield_kg, grade, water_used_m3 FROM harvest_yields WHERE water_used_m3 > 7500 ORDER BY water_used_m3 DESC;",
        ),
        (
            "simple_filter",
            "Count fields by crop variety planted in 2024.",
            "Filter fields by planting_date in 2024 and group by crop_variety.",
            "SELECT crop_variety, COUNT(*) AS field_count, ROUND(SUM(hectares), 1) AS total_hectares FROM fields WHERE planting_date BETWEEN '2024-01-01' AND '2024-12-31' GROUP BY crop_variety ORDER BY total_hectares DESC;",
        ),
        (
            "simple_filter",
            "List the 20 AgroProbe-X2 sensors with the highest remaining battery levels.",
            "Filter sensors for sensor_model = 'AgroProbe-X2' ordered by battery_pct DESC LIMIT 20.",
            "SELECT sensor_id, field_id, installed_date, battery_pct, status FROM sensors WHERE sensor_model = 'AgroProbe-X2' ORDER BY battery_pct DESC LIMIT 20;",
        ),
        # --- multi_join_agg (18) ---
        (
            "multi_join_agg",
            "Calculate total yield in kg and average water efficiency (kg per m3) by crop variety.",
            "Join fields and harvest_yields on field_id and group by crop_variety.",
            "SELECT fl.crop_variety, COUNT(h.harvest_id) AS harvest_count, ROUND(SUM(h.yield_kg), 1) AS total_yield_kg, ROUND(SUM(h.yield_kg) / SUM(h.water_used_m3), 2) AS kg_per_m3 FROM fields fl JOIN harvest_yields h ON fl.field_id = h.field_id GROUP BY fl.crop_variety ORDER BY kg_per_m3 DESC;",
        ),
        (
            "multi_join_agg",
            "Summarize total harvested yield and average yield per hectare across farm regions.",
            "Join farms, fields, and harvest_yields, grouping by farm region.",
            "SELECT fm.region, COUNT(DISTINCT fm.farm_id) AS farms, ROUND(SUM(h.yield_kg), 1) AS total_yield_kg, ROUND(SUM(h.yield_kg) / SUM(fl.hectares), 1) AS avg_kg_per_ha FROM farms fm JOIN fields fl ON fm.farm_id = fl.farm_id JOIN harvest_yields h ON fl.field_id = h.field_id GROUP BY fm.region ORDER BY total_yield_kg DESC;",
        ),
        (
            "multi_join_agg",
            "Compute mean soil moisture, nitrogen ppm, and soil temperature by soil type.",
            "Join farms, fields, sensors, and soil_telemetry, grouped by soil_type.",
            "SELECT fm.soil_type, COUNT(st.telemetry_id) AS readings, ROUND(AVG(st.moisture_pct), 2) AS avg_moisture, ROUND(AVG(st.nitrogen_ppm), 1) AS avg_nitrogen, ROUND(AVG(st.soil_temp_c), 1) AS avg_temp_c FROM farms fm JOIN fields fl ON fm.farm_id = fl.farm_id JOIN sensors s ON fl.field_id = s.field_id JOIN soil_telemetry st ON s.sensor_id = st.sensor_id GROUP BY fm.soil_type ORDER BY avg_moisture DESC;",
        ),
        (
            "multi_join_agg",
            "Compare average water used per harvest across different farm irrigation systems.",
            "Join farms, fields, and harvest_yields, grouping by irrigation_system.",
            "SELECT fm.irrigation_system, COUNT(h.harvest_id) AS harvests, ROUND(AVG(h.water_used_m3), 1) AS avg_water_m3, ROUND(AVG(h.yield_kg), 1) AS avg_yield_kg FROM farms fm JOIN fields fl ON fm.farm_id = fl.farm_id JOIN harvest_yields h ON fl.field_id = h.field_id GROUP BY fm.irrigation_system ORDER BY avg_water_m3 ASC;",
        ),
        (
            "multi_join_agg",
            "Count online, low_battery, and offline sensors per farm region.",
            "Join farms, fields, and sensors and group by region and sensor status.",
            "SELECT fm.region, s.status, COUNT(*) AS sensor_count FROM farms fm JOIN fields fl ON fm.farm_id = fl.farm_id JOIN sensors s ON fl.field_id = s.field_id GROUP BY fm.region, s.status ORDER BY fm.region, sensor_count DESC;",
        ),
        (
            "multi_join_agg",
            "Find the top 15 farms by Grade A harvest yield.",
            "Join farms, fields, and harvest_yields filtering grade = 'Grade A', grouped by farm.",
            "SELECT fm.farm_id, fm.farm_name, fm.region, ROUND(SUM(h.yield_kg), 1) AS grade_a_yield_kg FROM farms fm JOIN fields fl ON fm.farm_id = fl.farm_id JOIN harvest_yields h ON fl.field_id = h.field_id WHERE h.grade = 'Grade A' GROUP BY fm.farm_id, fm.farm_name, fm.region ORDER BY grade_a_yield_kg DESC LIMIT 15;",
        ),
        (
            "multi_join_agg",
            "Report average nitrogen ppm and moisture percentage for each crop variety.",
            "Join fields, sensors, and soil_telemetry, grouping by crop_variety.",
            "SELECT fl.crop_variety, COUNT(st.telemetry_id) AS readings, ROUND(AVG(st.nitrogen_ppm), 2) AS avg_nitrogen_ppm, ROUND(AVG(st.moisture_pct), 2) AS avg_moisture_pct FROM fields fl JOIN sensors s ON fl.field_id = s.field_id JOIN soil_telemetry st ON s.sensor_id = st.sensor_id GROUP BY fl.crop_variety ORDER BY avg_nitrogen_ppm DESC;",
        ),
        (
            "multi_join_agg",
            "Identify fields with at least 2 harvests and show their total yield and average water used.",
            "Join fields and harvest_yields, group by field, and apply HAVING COUNT(*) >= 2.",
            "SELECT fl.field_id, fl.field_code, fl.crop_variety, COUNT(h.harvest_id) AS harvest_count, ROUND(SUM(h.yield_kg), 1) AS total_yield_kg, ROUND(AVG(h.water_used_m3), 1) AS avg_water_m3 FROM fields fl JOIN harvest_yields h ON fl.field_id = h.field_id GROUP BY fl.field_id, fl.field_code, fl.crop_variety HAVING COUNT(h.harvest_id) >= 2 ORDER BY total_yield_kg DESC;",
        ),
        (
            "multi_join_agg",
            "Show sensor models with their average battery level and total telemetry readings logged.",
            "Left join sensors to soil_telemetry and aggregate by sensor_model.",
            "SELECT s.sensor_model, COUNT(DISTINCT s.sensor_id) AS total_sensors, ROUND(AVG(s.battery_pct), 1) AS avg_battery, COUNT(st.telemetry_id) AS telemetry_count FROM sensors s LEFT JOIN soil_telemetry st ON s.sensor_id = st.sensor_id GROUP BY s.sensor_model ORDER BY telemetry_count DESC;",
        ),
        (
            "multi_join_agg",
            "Compute Grade A share percentage by farm region.",
            "Join farms, fields, and harvest_yields and aggregate conditional Grade A rate per region.",
            "SELECT fm.region, COUNT(*) AS total_harvests, ROUND(100.0 * AVG(CASE WHEN h.grade = 'Grade A' THEN 1.0 ELSE 0.0 END), 2) AS grade_a_pct FROM farms fm JOIN fields fl ON fm.farm_id = fl.farm_id JOIN harvest_yields h ON fl.field_id = h.field_id GROUP BY fm.region ORDER BY grade_a_pct DESC;",
        ),
        (
            "multi_join_agg",
            "Find farms that have at least 3 fields planted across 2 or more crop varieties.",
            "Join farms and fields, group by farm, and filter HAVING COUNT(fl.field_id) >= 3 AND COUNT(DISTINCT fl.crop_variety) >= 2.",
            "SELECT fm.farm_id, fm.farm_name, fm.region, COUNT(fl.field_id) AS field_count, COUNT(DISTINCT fl.crop_variety) AS crop_varieties FROM farms fm JOIN fields fl ON fm.farm_id = fl.farm_id GROUP BY fm.farm_id, fm.farm_name, fm.region HAVING COUNT(fl.field_id) >= 3 AND COUNT(DISTINCT fl.crop_variety) >= 2 ORDER BY field_count DESC;",
        ),
        (
            "multi_join_agg",
            "List the 20 sensors with the highest average soil temperature recorded.",
            "Join sensors, fields, and soil_telemetry, group by sensor, and order by average soil_temp_c DESC.",
            "SELECT s.sensor_id, fl.field_code, s.sensor_model, COUNT(st.telemetry_id) AS readings, ROUND(AVG(st.soil_temp_c), 2) AS avg_temp_c FROM sensors s JOIN fields fl ON s.field_id = fl.field_id JOIN soil_telemetry st ON s.sensor_id = st.sensor_id GROUP BY s.sensor_id, fl.field_code, s.sensor_model ORDER BY avg_temp_c DESC LIMIT 20;",
        ),
        (
            "multi_join_agg",
            "Summarize harvest yields by harvest grade and soil type.",
            "Join farms, fields, and harvest_yields, grouped by grade and soil_type.",
            "SELECT h.grade, fm.soil_type, COUNT(*) AS harvests, ROUND(AVG(h.yield_kg), 1) AS avg_yield_kg FROM farms fm JOIN fields fl ON fm.farm_id = fl.farm_id JOIN harvest_yields h ON fl.field_id = h.field_id GROUP BY h.grade, fm.soil_type ORDER BY h.grade, avg_yield_kg DESC;",
        ),
        (
            "multi_join_agg",
            "Show average soil moisture per irrigation system for readings taken in 2024.",
            "Join farms, fields, sensors, and soil_telemetry filtered to 2024, grouped by irrigation_system.",
            "SELECT fm.irrigation_system, COUNT(st.telemetry_id) AS readings_2024, ROUND(AVG(st.moisture_pct), 2) AS avg_moisture_pct FROM farms fm JOIN fields fl ON fm.farm_id = fl.farm_id JOIN sensors s ON fl.field_id = s.field_id JOIN soil_telemetry st ON s.sensor_id = st.sensor_id WHERE st.recorded_ts BETWEEN '2024-01-01 00:00:00' AND '2024-12-31 23:59:59' GROUP BY fm.irrigation_system ORDER BY avg_moisture_pct DESC;",
        ),
        (
            "multi_join_agg",
            "Find crop varieties grown on farms with drip irrigation and their average yield.",
            "Join farms (irrigation_system = 'drip'), fields, and harvest_yields, grouped by crop_variety.",
            "SELECT fl.crop_variety, COUNT(h.harvest_id) AS harvests, ROUND(AVG(h.yield_kg), 1) AS avg_yield_kg FROM farms fm JOIN fields fl ON fm.farm_id = fl.farm_id JOIN harvest_yields h ON fl.field_id = h.field_id WHERE fm.irrigation_system = 'drip' GROUP BY fl.crop_variety ORDER BY avg_yield_kg DESC;",
        ),
        (
            "multi_join_agg",
            "Report average battery percentage and sensor count per farm soil type.",
            "Join farms, fields, and sensors, grouping by soil_type.",
            "SELECT fm.soil_type, COUNT(s.sensor_id) AS sensors, ROUND(AVG(s.battery_pct), 1) AS avg_battery_pct FROM farms fm JOIN fields fl ON fm.farm_id = fl.farm_id JOIN sensors s ON fl.field_id = s.field_id GROUP BY fm.soil_type ORDER BY avg_battery_pct DESC;",
        ),
        (
            "multi_join_agg",
            "Show fields whose total harvested kg exceeds 40,000 kg along with their farm name.",
            "Join farms, fields, and harvest_yields, group by field, and filter HAVING SUM(h.yield_kg) > 40000.",
            "SELECT fm.farm_name, fl.field_code, fl.crop_variety, ROUND(SUM(h.yield_kg), 1) AS total_yield_kg FROM farms fm JOIN fields fl ON fm.farm_id = fl.farm_id JOIN harvest_yields h ON fl.field_id = h.field_id GROUP BY fl.field_id, fm.farm_name, fl.field_code, fl.crop_variety HAVING SUM(h.yield_kg) > 40000 ORDER BY total_yield_kg DESC;",
        ),
        (
            "multi_join_agg",
            "Compare total planted hectares and sensor density across regions.",
            "Join farms, fields, and left-join sensors, grouped by farm region.",
            "SELECT fm.region, ROUND(SUM(DISTINCT fl.hectares), 1) AS sample_hectares, COUNT(DISTINCT fl.field_id) AS field_count, COUNT(s.sensor_id) AS sensor_count FROM farms fm JOIN fields fl ON fm.farm_id = fl.farm_id LEFT JOIN sensors s ON fl.field_id = s.field_id GROUP BY fm.region ORDER BY sensor_count DESC;",
        ),
        # --- cte_date_window (18) ---
        (
            "cte_date_window",
            "Compute monthly harvest yield totals and running cumulative yield across the dataset.",
            "Aggregate harvest_yields by YYYY-MM in a CTE, then compute SUM(monthly_yield) OVER (ORDER BY harvest_month).",
            "WITH monthly_harvest AS (SELECT strftime('%Y-%m', harvest_date) AS harvest_month, ROUND(SUM(yield_kg), 1) AS monthly_yield FROM harvest_yields GROUP BY harvest_month) SELECT harvest_month, monthly_yield, ROUND(SUM(monthly_yield) OVER (ORDER BY harvest_month), 1) AS cumulative_yield FROM monthly_harvest ORDER BY harvest_month;",
        ),
        (
            "cte_date_window",
            "Rank crop varieties within each region by total harvested weight.",
            "Sum yield_kg by region and crop_variety in a CTE, then apply RANK() OVER (PARTITION BY region ORDER BY total_kg DESC).",
            "WITH region_crops AS (SELECT fm.region, fl.crop_variety, ROUND(SUM(h.yield_kg), 1) AS total_kg FROM farms fm JOIN fields fl ON fm.farm_id = fl.farm_id JOIN harvest_yields h ON fl.field_id = h.field_id GROUP BY fm.region, fl.crop_variety) SELECT region, crop_variety, total_kg, RANK() OVER (PARTITION BY region ORDER BY total_kg DESC) AS crop_rank FROM region_crops ORDER BY region, crop_rank;",
        ),
        (
            "cte_date_window",
            "Show month-over-month average soil temperature and change from the prior month.",
            "Aggregate soil_telemetry by month in a CTE and use LAG() OVER (ORDER BY reading_month).",
            "WITH monthly_temp AS (SELECT strftime('%Y-%m', recorded_ts) AS reading_month, ROUND(AVG(soil_temp_c), 2) AS avg_temp_c FROM soil_telemetry GROUP BY reading_month) SELECT reading_month, avg_temp_c, LAG(avg_temp_c) OVER (ORDER BY reading_month) AS prev_month_temp, ROUND(avg_temp_c - LAG(avg_temp_c) OVER (ORDER BY reading_month), 2) AS temp_change FROM monthly_temp ORDER BY reading_month;",
        ),
        (
            "cte_date_window",
            "Find the latest telemetry reading for every active online sensor.",
            "Join sensors (status = 'online') with soil_telemetry, assign ROW_NUMBER() per sensor ordered by recorded_ts DESC, and keep rn = 1.",
            "WITH latest_tel AS (SELECT s.sensor_id, s.sensor_model, st.recorded_ts, st.moisture_pct, st.nitrogen_ppm, ROW_NUMBER() OVER (PARTITION BY s.sensor_id ORDER BY st.recorded_ts DESC, st.telemetry_id DESC) AS rn FROM sensors s JOIN soil_telemetry st ON s.sensor_id = st.sensor_id WHERE s.status = 'online') SELECT sensor_id, sensor_model, recorded_ts, moisture_pct, nitrogen_ppm FROM latest_tel WHERE rn = 1 ORDER BY sensor_id;",
        ),
        (
            "cte_date_window",
            "Calculate the number of growing days between planting and harvest and rank crops by mean growing duration.",
            "Use julianday(harvest_date) - julianday(planting_date) in a CTE, average by crop_variety, and rank.",
            "WITH grow_days AS (SELECT fl.crop_variety, julianday(h.harvest_date) - julianday(fl.planting_date) AS days_to_harvest FROM fields fl JOIN harvest_yields h ON fl.field_id = h.field_id), crop_avg AS (SELECT crop_variety, ROUND(AVG(days_to_harvest), 1) AS avg_days FROM grow_days GROUP BY crop_variety) SELECT crop_variety, avg_days, RANK() OVER (ORDER BY avg_days ASC) AS duration_rank FROM crop_avg ORDER BY duration_rank;",
        ),
        (
            "cte_date_window",
            "Compute a 3-month rolling average of monthly soil moisture readings.",
            "Group soil_telemetry by YYYY-MM in a CTE and apply AVG() OVER (ROWS BETWEEN 2 PRECEDING AND CURRENT ROW).",
            "WITH m_moist AS (SELECT strftime('%Y-%m', recorded_ts) AS month_str, ROUND(AVG(moisture_pct), 2) AS avg_moisture FROM soil_telemetry GROUP BY month_str) SELECT month_str, avg_moisture, ROUND(AVG(avg_moisture) OVER (ORDER BY month_str ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2) AS rolling_3m_moisture FROM m_moist ORDER BY month_str;",
        ),
        (
            "cte_date_window",
            "List the top 2 highest-yielding fields within each farm region.",
            "Sum yield_kg per field and region in a CTE, rank with ROW_NUMBER() per region, and filter rn <= 2.",
            "WITH field_yields AS (SELECT fm.region, fl.field_code, fl.crop_variety, ROUND(SUM(h.yield_kg), 1) AS total_kg FROM farms fm JOIN fields fl ON fm.farm_id = fl.farm_id JOIN harvest_yields h ON fl.field_id = h.field_id GROUP BY fm.region, fl.field_id, fl.field_code, fl.crop_variety), ranked AS (SELECT region, field_code, crop_variety, total_kg, ROW_NUMBER() OVER (PARTITION BY region ORDER BY total_kg DESC) AS rn FROM field_yields) SELECT region, field_code, crop_variety, total_kg, rn FROM ranked WHERE rn <= 2 ORDER BY region, rn;",
        ),
        (
            "cte_date_window",
            "Compare each irrigation system's average harvest yield against the global average yield.",
            "Aggregate avg yield per irrigation system in a CTE and compute overall mean with AVG() OVER ().",
            "WITH sys_yield AS (SELECT fm.irrigation_system, ROUND(AVG(h.yield_kg), 1) AS avg_yield FROM farms fm JOIN fields fl ON fm.farm_id = fl.farm_id JOIN harvest_yields h ON fl.field_id = h.field_id GROUP BY fm.irrigation_system) SELECT irrigation_system, avg_yield, ROUND(AVG(avg_yield) OVER (), 1) AS overall_avg, ROUND(avg_yield - AVG(avg_yield) OVER (), 1) AS diff_from_overall FROM sys_yield ORDER BY avg_yield DESC;",
        ),
        (
            "cte_date_window",
            "Compute quarterly water consumption across all harvests and each quarter's percentage of total water used.",
            "Aggregate water_used_m3 by harvest quarter in a CTE and divide by SUM() OVER ().",
            "WITH q_water AS (SELECT strftime('%Y', harvest_date) || '-Q' || ((CAST(strftime('%m', harvest_date) AS INTEGER) + 2) / 3) AS qtr, ROUND(SUM(water_used_m3), 1) AS water_m3 FROM harvest_yields GROUP BY qtr) SELECT qtr, water_m3, ROUND(100.0 * water_m3 / SUM(water_m3) OVER (), 2) AS pct_share FROM q_water ORDER BY qtr;",
        ),
        (
            "cte_date_window",
            "Track moisture delta between consecutive telemetry readings for sensors in the Heartland region.",
            "Filter Heartland telemetry in a CTE and compute moisture_pct - LAG(moisture_pct) OVER (PARTITION BY sensor_id ORDER BY recorded_ts).",
            "WITH heartland_tel AS (SELECT st.sensor_id, st.recorded_ts, st.moisture_pct, LAG(st.moisture_pct) OVER (PARTITION BY st.sensor_id ORDER BY st.recorded_ts, st.telemetry_id) AS prev_moisture FROM soil_telemetry st JOIN sensors s ON st.sensor_id = s.sensor_id JOIN fields fl ON s.field_id = fl.field_id JOIN farms fm ON fl.farm_id = fm.farm_id WHERE fm.region = 'Heartland') SELECT sensor_id, recorded_ts, moisture_pct, prev_moisture, ROUND(moisture_pct - prev_moisture, 2) AS moisture_delta FROM heartland_tel WHERE prev_moisture IS NOT NULL ORDER BY sensor_id, recorded_ts LIMIT 150;",
        ),
        (
            "cte_date_window",
            "Find sensors in the bottom quartile of battery percentage within each sensor model.",
            "Compute NTILE(4) OVER (PARTITION BY sensor_model ORDER BY battery_pct ASC) in a CTE and select quartile = 1.",
            "WITH bat_q AS (SELECT sensor_id, sensor_model, battery_pct, status, NTILE(4) OVER (PARTITION BY sensor_model ORDER BY battery_pct ASC) AS q FROM sensors) SELECT sensor_id, sensor_model, battery_pct, status FROM bat_q WHERE q = 1 ORDER BY sensor_model, battery_pct ASC;",
        ),
        (
            "cte_date_window",
            "Show monthly sensor installations from 2024 onward with a cumulative count.",
            "Group sensors installed since 2024-01-01 by YYYY-MM in a CTE and accumulate with SUM() OVER (ORDER BY install_month).",
            "WITH m_inst AS (SELECT strftime('%Y-%m', installed_date) AS install_month, COUNT(*) AS installed_cnt FROM sensors WHERE installed_date >= '2024-01-01' GROUP BY install_month) SELECT install_month, installed_cnt, SUM(installed_cnt) OVER (ORDER BY install_month) AS cumulative_installed FROM m_inst ORDER BY install_month;",
        ),
        (
            "cte_date_window",
            "Identify fields whose total yield exceeds the average yield of their crop variety.",
            "Sum field yields in a CTE, attach crop_variety mean using AVG() OVER (PARTITION BY crop_variety), and filter above average.",
            "WITH field_tot AS (SELECT fl.field_id, fl.field_code, fl.crop_variety, SUM(h.yield_kg) AS total_yield FROM fields fl JOIN harvest_yields h ON fl.field_id = h.field_id GROUP BY fl.field_id, fl.field_code, fl.crop_variety), with_crop_avg AS (SELECT field_id, field_code, crop_variety, ROUND(total_yield, 1) AS total_yield, ROUND(AVG(total_yield) OVER (PARTITION BY crop_variety), 1) AS crop_avg FROM field_tot) SELECT field_id, field_code, crop_variety, total_yield, crop_avg FROM with_crop_avg WHERE total_yield > crop_avg ORDER BY crop_variety, total_yield DESC;",
        ),
        (
            "cte_date_window",
            "Calculate cumulative Grade A harvest counts by month in 2024.",
            "Filter Grade A harvests in 2024 grouped by YYYY-MM in a CTE and apply running SUM() OVER (ORDER BY m).",
            "WITH ga_m AS (SELECT strftime('%Y-%m', harvest_date) AS h_month, COUNT(*) AS grade_a_cnt FROM harvest_yields WHERE grade = 'Grade A' AND harvest_date BETWEEN '2024-01-01' AND '2024-12-31' GROUP BY h_month) SELECT h_month, grade_a_cnt, SUM(grade_a_cnt) OVER (ORDER BY h_month) AS cumulative_grade_a FROM ga_m ORDER BY h_month;",
        ),
        (
            "cte_date_window",
            "Rank soil types by average nitrogen ppm across all 2025 telemetry readings.",
            "Join farms, fields, sensors, and 2025 soil_telemetry in a CTE, aggregate by soil_type, and rank.",
            "WITH n_2025 AS (SELECT fm.soil_type, ROUND(AVG(st.nitrogen_ppm), 2) AS avg_n_ppm FROM farms fm JOIN fields fl ON fm.farm_id = fl.farm_id JOIN sensors s ON fl.field_id = s.field_id JOIN soil_telemetry st ON s.sensor_id = st.sensor_id WHERE st.recorded_ts >= '2025-01-01 00:00:00' GROUP BY fm.soil_type) SELECT soil_type, avg_n_ppm, DENSE_RANK() OVER (ORDER BY avg_n_ppm DESC) AS nitrogen_rank FROM n_2025 ORDER BY nitrogen_rank;",
        ),
        (
            "cte_date_window",
            "Find the peak moisture reading per crop variety and compare it against that crop's mean moisture.",
            "Aggregate max and avg moisture per crop_variety in a CTE and compute spread.",
            "WITH crop_moist AS (SELECT fl.crop_variety, ROUND(MAX(st.moisture_pct), 2) AS peak_moisture, ROUND(AVG(st.moisture_pct), 2) AS mean_moisture FROM fields fl JOIN sensors s ON fl.field_id = s.field_id JOIN soil_telemetry st ON s.sensor_id = st.sensor_id GROUP BY fl.crop_variety) SELECT crop_variety, peak_moisture, mean_moisture, ROUND(peak_moisture - mean_moisture, 2) AS spread, RANK() OVER (ORDER BY mean_moisture DESC) AS moisture_rank FROM crop_moist ORDER BY moisture_rank;",
        ),
        (
            "cte_date_window",
            "Compute monthly telemetry reading counts per sensor model along with share of monthly readings.",
            "Group telemetry and sensors by month and sensor_model in a CTE, then divide by SUM() OVER (PARTITION BY reading_month).",
            "WITH mod_m AS (SELECT strftime('%Y-%m', st.recorded_ts) AS reading_month, s.sensor_model, COUNT(*) AS reading_cnt FROM soil_telemetry st JOIN sensors s ON st.sensor_id = s.sensor_id GROUP BY reading_month, s.sensor_model) SELECT reading_month, sensor_model, reading_cnt, ROUND(100.0 * reading_cnt / SUM(reading_cnt) OVER (PARTITION BY reading_month), 1) AS monthly_share_pct FROM mod_m ORDER BY reading_month, reading_cnt DESC;",
        ),
        (
            "cte_date_window",
            "Find the earliest planting date and latest harvest date for each farm, ranked by span in days.",
            "Join farms, fields, and harvest_yields in a CTE to compute span via julianday and rank descending.",
            "WITH spans AS (SELECT fm.farm_id, fm.farm_name, MIN(fl.planting_date) AS first_plant, MAX(h.harvest_date) AS last_harvest, CAST(julianday(MAX(h.harvest_date)) - julianday(MIN(fl.planting_date)) AS INTEGER) AS active_span_days FROM farms fm JOIN fields fl ON fm.farm_id = fl.farm_id JOIN harvest_yields h ON fl.field_id = h.field_id GROUP BY fm.farm_id, fm.farm_name) SELECT farm_id, farm_name, first_plant, last_harvest, active_span_days, RANK() OVER (ORDER BY active_span_days DESC) AS span_rank FROM spans ORDER BY span_rank LIMIT 50;",
        ),
        # --- unanswerable_missing_col (7) ---
        (
            "unanswerable_missing_col",
            "What was the total revenue in USD earned from Grade A harvests in 2024?",
            "Unanswerable: harvest_yields contains yield_kg, grade, and water_used_m3, with no crop price or revenue column.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "List farms that applied organic pesticide more than twice this season.",
            "Unanswerable: there is no pesticide application table or column in the agritech schema.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "Show average daily rainfall in millimeters for each farm region.",
            "Unanswerable: soil_telemetry only records moisture_pct, nitrogen_ppm, and soil_temp_c, with no rainfall or weather precipitation column.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "Which farmer or owner manages the highest-yielding farm?",
            "Unanswerable: the farms table tracks farm_name, region, total_hectares, soil_type, and irrigation_system, without an owner or manager name column.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "Find sensors with soil pH below 5.5 across Sweet Corn fields.",
            "Unanswerable: soil_telemetry stores moisture_pct, nitrogen_ppm, and soil_temp_c, but has no soil pH column.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "What is the fertilizer cost per hectare for each field?",
            "Unanswerable: neither fields nor soil_telemetry tracks fertilizer quantity or cost.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "Show fields located in California versus Oregon by latitude and longitude.",
            "Unanswerable: farms has a region label and fields has elevation_m, but no state, latitude, or longitude columns exist.",
            None,
        ),
        # --- unanswerable_ambiguous (5) ---
        (
            "unanswerable_ambiguous",
            "Which sensors are unhealthy and need replacement?",
            "Ambiguous: 'unhealthy' could mean status != 'online', battery_pct below an unspecified threshold, or stale telemetry timestamps.",
            None,
        ),
        (
            "unanswerable_ambiguous",
            "Show all profitable farms in the Heartland region.",
            "Ambiguous: profitability cannot be computed without revenue/cost columns, and no yield-per-hectare proxy threshold is specified.",
            None,
        ),
        (
            "unanswerable_ambiguous",
            "Identify fields with ideal soil conditions for Corn.",
            "Ambiguous: 'ideal soil conditions' has no explicit numeric ranges for moisture_pct, nitrogen_ppm, or soil_temp_c in the query or schema.",
            None,
        ),
        (
            "unanswerable_ambiguous",
            "List our best harvests from last season.",
            "Ambiguous: both 'best' (top yield_kg, Grade A, or water efficiency) and 'last season' (unspecified calendar dates) are undefined.",
            None,
        ),
        (
            "unanswerable_ambiguous",
            "Which farms are wasting water?",
            "Ambiguous: 'wasting water' has no threshold on water_used_m3 or water-per-kilogram yield ratio.",
            None,
        ),
    ],
    "edtech_learning_platform": [
        # --- simple_filter (12) ---
        (
            "simple_filter",
            "List all advanced courses priced at $79 or higher.",
            "Filter courses on difficulty = 'advanced' and price_usd >= 79.0.",
            "SELECT course_id, course_title, subject, price_usd, published_date FROM courses WHERE difficulty = 'advanced' AND price_usd >= 79.0 ORDER BY price_usd DESC, course_id;",
        ),
        (
            "simple_filter",
            "Find learners on the team_pro plan with a daily goal of at least 45 minutes.",
            "Filter learners where subscription_plan = 'team_pro' and daily_goal_mins >= 45.",
            "SELECT learner_id, full_name, country, signup_date, daily_goal_mins FROM learners WHERE subscription_plan = 'team_pro' AND daily_goal_mins >= 45 ORDER BY signup_date;",
        ),
        (
            "simple_filter",
            "Show instructors specializing in Python or Machine Learning with an average rating of 4.7 or above.",
            "Filter instructors by expertise IN ('Python', 'Machine Learning') and avg_rating >= 4.7.",
            "SELECT instructor_id, full_name, expertise, country, avg_rating FROM instructors WHERE expertise IN ('Python', 'Machine Learning') AND avg_rating >= 4.7 ORDER BY avg_rating DESC;",
        ),
        (
            "simple_filter",
            "Retrieve the 25 quiz submissions with the highest scores on first attempts.",
            "Filter quiz_submissions for attempt_number = 1 ordered by score_pct DESC LIMIT 25.",
            "SELECT submission_id, enrollment_id, quiz_module, submitted_ts, score_pct FROM quiz_submissions WHERE attempt_number = 1 ORDER BY score_pct DESC, submission_id LIMIT 25;",
        ),
        (
            "simple_filter",
            "List incomplete course enrollments that have reached at least 75% progress.",
            "Filter course_enrollments where completed_date IS NULL and progress_pct >= 75.0.",
            "SELECT enrollment_id, learner_id, course_id, enrolled_date, progress_pct FROM course_enrollments WHERE completed_date IS NULL AND progress_pct >= 75.0 ORDER BY progress_pct DESC;",
        ),
        (
            "simple_filter",
            "Count learners by country and subscription plan.",
            "Group learners by country and subscription_plan and count rows.",
            "SELECT country, subscription_plan, COUNT(*) AS learner_count FROM learners GROUP BY country, subscription_plan ORDER BY country, learner_count DESC;",
        ),
        (
            "simple_filter",
            "Show all free courses published in 2024.",
            "Filter courses on price_usd = 0.0 and published_date in 2024.",
            "SELECT course_id, course_title, subject, difficulty, published_date FROM courses WHERE price_usd = 0.0 AND published_date BETWEEN '2024-01-01' AND '2024-12-31' ORDER BY published_date;",
        ),
        (
            "simple_filter",
            "Find failing quiz submissions on third attempts.",
            "Filter quiz_submissions where attempt_number = 3 and passed = 0.",
            "SELECT submission_id, enrollment_id, quiz_module, submitted_ts, score_pct FROM quiz_submissions WHERE attempt_number = 3 AND passed = 0 ORDER BY score_pct ASC;",
        ),
        (
            "simple_filter",
            "List courses in Cloud Architecture or Data Science ordered by price ascending.",
            "Filter courses on subject IN ('Cloud Architecture', 'Data Science') ordered by price_usd ASC.",
            "SELECT course_id, course_title, subject, difficulty, price_usd FROM courses WHERE subject IN ('Cloud Architecture', 'Data Science') ORDER BY price_usd ASC, course_id;",
        ),
        (
            "simple_filter",
            "Show enrollments completed during 2024.",
            "Filter course_enrollments where completed_date BETWEEN '2024-01-01' AND '2024-12-31'.",
            "SELECT enrollment_id, learner_id, course_id, enrolled_date, completed_date FROM course_enrollments WHERE completed_date BETWEEN '2024-01-01' AND '2024-12-31' ORDER BY completed_date;",
        ),
        (
            "simple_filter",
            "Count courses by subject and difficulty level.",
            "Group courses by subject and difficulty and count rows.",
            "SELECT subject, difficulty, COUNT(*) AS course_count, ROUND(AVG(price_usd), 2) AS avg_price FROM courses GROUP BY subject, difficulty ORDER BY subject, course_count DESC;",
        ),
        (
            "simple_filter",
            "Find learners from India or Brazil who signed up in 2025.",
            "Filter learners by country IN ('India', 'Brazil') and signup_date >= '2025-01-01'.",
            "SELECT learner_id, full_name, country, subscription_plan, signup_date FROM learners WHERE country IN ('India', 'Brazil') AND signup_date >= '2025-01-01' ORDER BY signup_date;",
        ),
        # --- multi_join_agg (18) ---
        (
            "multi_join_agg",
            "Compute course enrollment counts and completion rates by course subject.",
            "Join courses and course_enrollments, grouping by subject.",
            "SELECT c.subject, COUNT(e.enrollment_id) AS total_enrollments, SUM(CASE WHEN e.completed_date IS NOT NULL THEN 1 ELSE 0 END) AS completions, ROUND(100.0 * AVG(CASE WHEN e.completed_date IS NOT NULL THEN 1.0 ELSE 0.0 END), 2) AS completion_pct FROM courses c JOIN course_enrollments e ON c.course_id = e.course_id GROUP BY c.subject ORDER BY completion_pct DESC;",
        ),
        (
            "multi_join_agg",
            "Show average quiz score and pass rate by learner subscription plan.",
            "Join learners, course_enrollments, and quiz_submissions, grouped by subscription_plan.",
            "SELECT l.subscription_plan, COUNT(q.submission_id) AS total_quizzes, ROUND(AVG(q.score_pct), 2) AS avg_score_pct, ROUND(100.0 * AVG(q.passed), 2) AS pass_rate_pct FROM learners l JOIN course_enrollments e ON l.learner_id = e.learner_id JOIN quiz_submissions q ON e.enrollment_id = q.enrollment_id GROUP BY l.subscription_plan ORDER BY avg_score_pct DESC;",
        ),
        (
            "multi_join_agg",
            "List the 15 instructors with the highest total course enrollments.",
            "Join instructors, courses, and course_enrollments and aggregate by instructor.",
            "SELECT i.instructor_id, i.full_name, i.expertise, COUNT(e.enrollment_id) AS enrollments, ROUND(AVG(e.progress_pct), 1) AS avg_progress FROM instructors i JOIN courses c ON i.instructor_id = c.instructor_id JOIN course_enrollments e ON c.course_id = e.course_id GROUP BY i.instructor_id, i.full_name, i.expertise ORDER BY enrollments DESC, avg_progress DESC LIMIT 15;",
        ),
        (
            "multi_join_agg",
            "Compare quiz pass rates across course difficulty levels and quiz attempt numbers.",
            "Join courses, course_enrollments, and quiz_submissions, grouping by difficulty and attempt_number.",
            "SELECT c.difficulty, q.attempt_number, COUNT(*) AS submissions, ROUND(AVG(q.score_pct), 2) AS avg_score, ROUND(100.0 * AVG(q.passed), 2) AS pass_pct FROM courses c JOIN course_enrollments e ON c.course_id = e.course_id JOIN quiz_submissions q ON e.enrollment_id = q.enrollment_id GROUP BY c.difficulty, q.attempt_number ORDER BY c.difficulty, q.attempt_number;",
        ),
        (
            "multi_join_agg",
            "Calculate gross list-price enrollment value (sum of course price_usd) per learner country.",
            "Join learners, course_enrollments, and courses, summing price_usd by learner country.",
            "SELECT l.country, COUNT(e.enrollment_id) AS enrollments, ROUND(SUM(c.price_usd), 2) AS gross_enrollment_value FROM learners l JOIN course_enrollments e ON l.learner_id = e.learner_id JOIN courses c ON e.course_id = c.course_id GROUP BY l.country ORDER BY gross_enrollment_value DESC;",
        ),
        (
            "multi_join_agg",
            "Find learners who completed at least 2 courses and show their average quiz score.",
            "Join learners, course_enrollments (completed_date IS NOT NULL), and quiz_submissions, filtering HAVING COUNT(DISTINCT e.enrollment_id) >= 2.",
            "SELECT l.learner_id, l.full_name, l.country, COUNT(DISTINCT e.enrollment_id) AS completed_courses, ROUND(AVG(q.score_pct), 1) AS avg_quiz_score FROM learners l JOIN course_enrollments e ON l.learner_id = e.learner_id JOIN quiz_submissions q ON e.enrollment_id = q.enrollment_id WHERE e.completed_date IS NOT NULL GROUP BY l.learner_id, l.full_name, l.country HAVING COUNT(DISTINCT e.enrollment_id) >= 2 ORDER BY completed_courses DESC, avg_quiz_score DESC;",
        ),
        (
            "multi_join_agg",
            "Summarize enrollment progress and average quiz scores by quiz module.",
            "Join quiz_submissions and course_enrollments, grouped by quiz_module.",
            "SELECT q.quiz_module, COUNT(*) AS submission_count, ROUND(AVG(q.score_pct), 2) AS avg_score, ROUND(AVG(e.progress_pct), 1) AS avg_course_progress FROM quiz_submissions q JOIN course_enrollments e ON q.enrollment_id = e.enrollment_id GROUP BY q.quiz_module ORDER BY q.quiz_module;",
        ),
        (
            "multi_join_agg",
            "Show instructor countries and average quiz scores achieved by learners taking their courses.",
            "Join instructors, courses, course_enrollments, and quiz_submissions grouped by instructor country.",
            "SELECT i.country AS instructor_country, COUNT(DISTINCT c.course_id) AS courses, COUNT(q.submission_id) AS quiz_submissions, ROUND(AVG(q.score_pct), 2) AS avg_score FROM instructors i JOIN courses c ON i.instructor_id = c.instructor_id JOIN course_enrollments e ON c.course_id = e.course_id JOIN quiz_submissions q ON e.enrollment_id = q.enrollment_id GROUP BY i.country ORDER BY avg_score DESC;",
        ),
        (
            "multi_join_agg",
            "Identify courses with at least 4 enrollments and average progress under 60%.",
            "Join courses and course_enrollments, group by course, and filter HAVING COUNT(*) >= 4 AND AVG(progress_pct) < 60.0.",
            "SELECT c.course_id, c.course_title, c.subject, COUNT(e.enrollment_id) AS enrollments, ROUND(AVG(e.progress_pct), 1) AS avg_progress FROM courses c JOIN course_enrollments e ON c.course_id = e.course_id GROUP BY c.course_id, c.course_title, c.subject HAVING COUNT(e.enrollment_id) >= 4 AND AVG(e.progress_pct) < 60.0 ORDER BY avg_progress ASC;",
        ),
        (
            "multi_join_agg",
            "Compare completion rates between free courses and paid courses across subjects.",
            "Join courses and course_enrollments and group by subject and free vs paid pricing tier.",
            "SELECT c.subject, CASE WHEN c.price_usd = 0 THEN 'free' ELSE 'paid' END AS pricing_tier, COUNT(*) AS enrollments, ROUND(100.0 * AVG(CASE WHEN e.completed_date IS NOT NULL THEN 1.0 ELSE 0.0 END), 2) AS completion_pct FROM courses c JOIN course_enrollments e ON c.course_id = e.course_id GROUP BY c.subject, pricing_tier ORDER BY c.subject, pricing_tier;",
        ),
        (
            "multi_join_agg",
            "Report average daily study goal minutes and average course progress per subject.",
            "Join learners, course_enrollments, and courses grouped by subject.",
            "SELECT c.subject, ROUND(AVG(l.daily_goal_mins), 1) AS avg_daily_goal, ROUND(AVG(e.progress_pct), 1) AS avg_progress FROM learners l JOIN course_enrollments e ON l.learner_id = e.learner_id JOIN courses c ON e.course_id = c.course_id GROUP BY c.subject ORDER BY avg_progress DESC;",
        ),
        (
            "multi_join_agg",
            "Find instructors rated 4.8 or higher whose courses generated at least 5 enrollments.",
            "Join instructors, courses, and course_enrollments filtering i.avg_rating >= 4.8 and HAVING COUNT(e.enrollment_id) >= 5.",
            "SELECT i.instructor_id, i.full_name, i.avg_rating, COUNT(e.enrollment_id) AS total_enrollments FROM instructors i JOIN courses c ON i.instructor_id = c.instructor_id JOIN course_enrollments e ON c.course_id = e.course_id WHERE i.avg_rating >= 4.8 GROUP BY i.instructor_id, i.full_name, i.avg_rating HAVING COUNT(e.enrollment_id) >= 5 ORDER BY total_enrollments DESC;",
        ),
        (
            "multi_join_agg",
            "Show quiz pass rates by learner daily goal minutes bucket.",
            "Join learners, course_enrollments, and quiz_submissions grouped by daily_goal_mins.",
            "SELECT l.daily_goal_mins, COUNT(q.submission_id) AS quiz_count, ROUND(AVG(q.score_pct), 2) AS avg_score, ROUND(100.0 * AVG(q.passed), 2) AS pass_rate_pct FROM learners l JOIN course_enrollments e ON l.learner_id = e.learner_id JOIN quiz_submissions q ON e.enrollment_id = q.enrollment_id GROUP BY l.daily_goal_mins ORDER BY l.daily_goal_mins;",
        ),
        (
            "multi_join_agg",
            "Count enrollments and distinct learners per course difficulty and learner subscription plan.",
            "Join learners, course_enrollments, and courses grouped by difficulty and subscription_plan.",
            "SELECT c.difficulty, l.subscription_plan, COUNT(e.enrollment_id) AS enrollments, COUNT(DISTINCT l.learner_id) AS unique_learners FROM learners l JOIN course_enrollments e ON l.learner_id = e.learner_id JOIN courses c ON e.course_id = c.course_id GROUP BY c.difficulty, l.subscription_plan ORDER BY c.difficulty, enrollments DESC;",
        ),
        (
            "multi_join_agg",
            "Find learners who enrolled in courses in 2024 but have zero quiz submissions.",
            "Left join course_enrollments (2024) to quiz_submissions and learners, keeping q.submission_id IS NULL.",
            "SELECT l.learner_id, l.full_name, e.enrollment_id, e.enrolled_date, e.progress_pct FROM learners l JOIN course_enrollments e ON l.learner_id = e.learner_id LEFT JOIN quiz_submissions q ON e.enrollment_id = q.enrollment_id WHERE e.enrolled_date BETWEEN '2024-01-01' AND '2024-12-31' AND q.submission_id IS NULL ORDER BY e.enrolled_date;",
        ),
        (
            "multi_join_agg",
            "Summarize average quiz attempts and pass rates for each course subject.",
            "Join courses, course_enrollments, and quiz_submissions grouped by subject.",
            "SELECT c.subject, ROUND(AVG(q.attempt_number), 2) AS avg_attempts, ROUND(100.0 * AVG(q.passed), 2) AS pass_pct FROM courses c JOIN course_enrollments e ON c.course_id = e.course_id JOIN quiz_submissions q ON e.enrollment_id = q.enrollment_id GROUP BY c.subject ORDER BY pass_pct DESC;",
        ),
        (
            "multi_join_agg",
            "Show the top 20 courses by number of passed quiz submissions.",
            "Join courses, course_enrollments, and quiz_submissions filtering passed = 1, grouped by course.",
            "SELECT c.course_id, c.course_title, c.subject, COUNT(q.submission_id) AS passed_quizzes FROM courses c JOIN course_enrollments e ON c.course_id = e.course_id JOIN quiz_submissions q ON e.enrollment_id = q.enrollment_id WHERE q.passed = 1 GROUP BY c.course_id, c.course_title, c.subject ORDER BY passed_quizzes DESC LIMIT 20;",
        ),
        (
            "multi_join_agg",
            "Compare average quiz scores between learners who completed their course and those still in progress.",
            "Join course_enrollments and quiz_submissions grouped by completion status.",
            "SELECT CASE WHEN e.completed_date IS NOT NULL THEN 'completed' ELSE 'in_progress' END AS status, COUNT(q.submission_id) AS quiz_count, ROUND(AVG(q.score_pct), 2) AS avg_score FROM course_enrollments e JOIN quiz_submissions q ON e.enrollment_id = q.enrollment_id GROUP BY status;",
        ),
        # --- cte_date_window (18) ---
        (
            "cte_date_window",
            "Compute monthly new course enrollments and cumulative enrollments over time.",
            "Group course_enrollments by YYYY-MM in a CTE, then compute SUM() OVER (ORDER BY enroll_month).",
            "WITH m_enr AS (SELECT strftime('%Y-%m', enrolled_date) AS enroll_month, COUNT(*) AS new_enrollments FROM course_enrollments GROUP BY enroll_month) SELECT enroll_month, new_enrollments, SUM(new_enrollments) OVER (ORDER BY enroll_month) AS cumulative_enrollments FROM m_enr ORDER BY enroll_month;",
        ),
        (
            "cte_date_window",
            "Rank courses within each subject by total enrollment count.",
            "Count enrollments per course in a CTE and rank within subject via RANK() OVER (PARTITION BY subject ORDER BY enrollments DESC).",
            "WITH c_cnt AS (SELECT c.course_id, c.course_title, c.subject, COUNT(e.enrollment_id) AS enrollments FROM courses c JOIN course_enrollments e ON c.course_id = e.course_id GROUP BY c.course_id, c.course_title, c.subject) SELECT course_id, course_title, subject, enrollments, RANK() OVER (PARTITION BY subject ORDER BY enrollments DESC) AS subject_rank FROM c_cnt ORDER BY subject, subject_rank LIMIT 150;",
        ),
        (
            "cte_date_window",
            "Calculate average days to complete a course by difficulty level and rank difficulties fastest to slowest.",
            "Use julianday(completed_date) - julianday(enrolled_date) for completed enrollments in a CTE, group by difficulty, and rank.",
            "WITH comp_days AS (SELECT c.difficulty, julianday(e.completed_date) - julianday(e.enrolled_date) AS days_to_complete FROM course_enrollments e JOIN courses c ON e.course_id = c.course_id WHERE e.completed_date IS NOT NULL), diff_avg AS (SELECT difficulty, COUNT(*) AS completions, ROUND(AVG(days_to_complete), 1) AS avg_days FROM comp_days GROUP BY difficulty) SELECT difficulty, completions, avg_days, RANK() OVER (ORDER BY avg_days ASC) AS speed_rank FROM diff_avg ORDER BY speed_rank;",
        ),
        (
            "cte_date_window",
            "Show each learner's most recent quiz submission and its score.",
            "Partition quiz_submissions joined with course_enrollments by learner_id ordered by submitted_ts DESC using ROW_NUMBER().",
            "WITH ranked_q AS (SELECT e.learner_id, q.submission_id, q.quiz_module, q.submitted_ts, q.score_pct, ROW_NUMBER() OVER (PARTITION BY e.learner_id ORDER BY q.submitted_ts DESC, q.submission_id DESC) AS rn FROM quiz_submissions q JOIN course_enrollments e ON q.enrollment_id = e.enrollment_id) SELECT learner_id, submission_id, quiz_module, submitted_ts, score_pct FROM ranked_q WHERE rn = 1 ORDER BY submitted_ts DESC;",
        ),
        (
            "cte_date_window",
            "Compute month-over-month quiz submission volume and percentage growth in 2024.",
            "Aggregate 2024 quiz submissions by YYYY-MM in a CTE and compare against LAG(submissions) OVER (ORDER BY sub_month).",
            "WITH m_sub AS (SELECT strftime('%Y-%m', submitted_ts) AS sub_month, COUNT(*) AS submissions FROM quiz_submissions WHERE submitted_ts BETWEEN '2024-01-01 00:00:00' AND '2024-12-31 23:59:59' GROUP BY sub_month) SELECT sub_month, submissions, LAG(submissions) OVER (ORDER BY sub_month) AS prev_month, ROUND(100.0 * (submissions - LAG(submissions) OVER (ORDER BY sub_month)) / LAG(submissions) OVER (ORDER BY sub_month), 1) AS mom_pct FROM m_sub ORDER BY sub_month;",
        ),
        (
            "cte_date_window",
            "Calculate a 3-month rolling average of course completions.",
            "Group completed enrollments by completion month in a CTE and use AVG() OVER (ROWS BETWEEN 2 PRECEDING AND CURRENT ROW).",
            "WITH m_comp AS (SELECT strftime('%Y-%m', completed_date) AS comp_month, COUNT(*) AS completions FROM course_enrollments WHERE completed_date IS NOT NULL GROUP BY comp_month) SELECT comp_month, completions, ROUND(AVG(completions) OVER (ORDER BY comp_month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 1) AS rolling_3m_completions FROM m_comp ORDER BY comp_month;",
        ),
        (
            "cte_date_window",
            "Find the top 2 instructors by gross enrollment revenue within each expertise area.",
            "Sum course price_usd per instructor in a CTE, apply ROW_NUMBER() per expertise, and filter rn <= 2.",
            "WITH inst_rev AS (SELECT i.expertise, i.instructor_id, i.full_name, ROUND(SUM(c.price_usd), 2) AS gross_rev FROM instructors i JOIN courses c ON i.instructor_id = c.instructor_id JOIN course_enrollments e ON c.course_id = e.course_id GROUP BY i.expertise, i.instructor_id, i.full_name), ranked AS (SELECT expertise, instructor_id, full_name, gross_rev, ROW_NUMBER() OVER (PARTITION BY expertise ORDER BY gross_rev DESC, instructor_id) AS rn FROM inst_rev) SELECT expertise, instructor_id, full_name, gross_rev, rn FROM ranked WHERE rn <= 2 ORDER BY expertise, rn;",
        ),
        (
            "cte_date_window",
            "Track score change between consecutive quiz submissions within the same enrollment.",
            "Use LAG(score_pct) OVER (PARTITION BY enrollment_id ORDER BY submitted_ts, submission_id) in a CTE.",
            "WITH q_prog AS (SELECT enrollment_id, quiz_module, submitted_ts, score_pct, LAG(score_pct) OVER (PARTITION BY enrollment_id ORDER BY submitted_ts, submission_id) AS prev_score FROM quiz_submissions) SELECT enrollment_id, quiz_module, submitted_ts, score_pct, prev_score, ROUND(score_pct - prev_score, 1) AS score_delta FROM q_prog WHERE prev_score IS NOT NULL ORDER BY enrollment_id, submitted_ts LIMIT 200;",
        ),
        (
            "cte_date_window",
            "Show quarterly learner signups and each quarter's share of total signups.",
            "Aggregate learners by signup quarter in a CTE and compute percentage share via SUM() OVER ().",
            "WITH q_sign AS (SELECT strftime('%Y', signup_date) || '-Q' || ((CAST(strftime('%m', signup_date) AS INTEGER) + 2) / 3) AS qtr, COUNT(*) AS signups FROM learners GROUP BY qtr) SELECT qtr, signups, ROUND(100.0 * signups / SUM(signups) OVER (), 2) AS share_pct FROM q_sign ORDER BY qtr;",
        ),
        (
            "cte_date_window",
            "Identify courses whose completion rate exceeds their subject's average completion rate.",
            "Compute per-course completion rate in a CTE and compare against AVG(comp_rate) OVER (PARTITION BY subject).",
            "WITH c_rates AS (SELECT c.course_id, c.course_title, c.subject, AVG(CASE WHEN e.completed_date IS NOT NULL THEN 1.0 ELSE 0.0 END) AS comp_rate FROM courses c JOIN course_enrollments e ON c.course_id = e.course_id GROUP BY c.course_id, c.course_title, c.subject), with_sub AS (SELECT course_id, course_title, subject, ROUND(100.0 * comp_rate, 1) AS comp_pct, ROUND(100.0 * AVG(comp_rate) OVER (PARTITION BY subject), 1) AS subject_avg_pct FROM c_rates) SELECT course_id, course_title, subject, comp_pct, subject_avg_pct FROM with_sub WHERE comp_pct > subject_avg_pct ORDER BY subject, comp_pct DESC;",
        ),
        (
            "cte_date_window",
            "Find learners whose average quiz score ranks in the top quartile (NTILE 4) of active quiz takers.",
            "Average score per learner in a CTE, compute NTILE(4) OVER (ORDER BY avg_score DESC), and keep quartile 1.",
            "WITH l_scores AS (SELECT e.learner_id, l.full_name, ROUND(AVG(q.score_pct), 2) AS avg_score FROM learners l JOIN course_enrollments e ON l.learner_id = e.learner_id JOIN quiz_submissions q ON e.enrollment_id = q.enrollment_id GROUP BY e.learner_id, l.full_name), quartiles AS (SELECT learner_id, full_name, avg_score, NTILE(4) OVER (ORDER BY avg_score DESC) AS q FROM l_scores) SELECT learner_id, full_name, avg_score FROM quartiles WHERE q = 1 ORDER BY avg_score DESC;",
        ),
        (
            "cte_date_window",
            "Compute running cumulative gross enrollment revenue by month in 2025.",
            "Join course_enrollments and courses for 2025, group by month in a CTE, and accumulate via SUM() OVER (ORDER BY enroll_month).",
            "WITH rev_2025 AS (SELECT strftime('%Y-%m', e.enrolled_date) AS enroll_month, ROUND(SUM(c.price_usd), 2) AS monthly_rev FROM course_enrollments e JOIN courses c ON e.course_id = c.course_id WHERE e.enrolled_date >= '2025-01-01' GROUP BY enroll_month) SELECT enroll_month, monthly_rev, ROUND(SUM(monthly_rev) OVER (ORDER BY enroll_month), 2) AS cumulative_rev FROM rev_2025 ORDER BY enroll_month;",
        ),
        (
            "cte_date_window",
            "Rank learner countries by quiz pass rate within each subscription plan.",
            "Join learners, course_enrollments, and quiz_submissions in a CTE, aggregate by subscription_plan and country, then apply RANK().",
            "WITH plan_country AS (SELECT l.subscription_plan, l.country, ROUND(100.0 * AVG(q.passed), 2) AS pass_rate FROM learners l JOIN course_enrollments e ON l.learner_id = e.learner_id JOIN quiz_submissions q ON e.enrollment_id = q.enrollment_id GROUP BY l.subscription_plan, l.country) SELECT subscription_plan, country, pass_rate, RANK() OVER (PARTITION BY subscription_plan ORDER BY pass_rate DESC) AS plan_rank FROM plan_country ORDER BY subscription_plan, plan_rank;",
        ),
        (
            "cte_date_window",
            "Compare monthly average quiz score against the overall platform average score.",
            "Aggregate quiz_submissions by YYYY-MM in a CTE and compute overall mean via AVG() OVER ().",
            "WITH m_score AS (SELECT strftime('%Y-%m', submitted_ts) AS sub_month, ROUND(AVG(score_pct), 2) AS monthly_avg FROM quiz_submissions GROUP BY sub_month) SELECT sub_month, monthly_avg, ROUND(AVG(monthly_avg) OVER (), 2) AS overall_avg, ROUND(monthly_avg - AVG(monthly_avg) OVER (), 2) AS variance FROM m_score ORDER BY sub_month;",
        ),
        (
            "cte_date_window",
            "Determine how many days after course publication each course received its first enrollment.",
            "Use MIN(enrolled_date) per course in a CTE, compute julianday difference from published_date, and rank.",
            "WITH first_enr AS (SELECT c.course_id, c.course_title, c.published_date, MIN(e.enrolled_date) AS first_enrolled FROM courses c JOIN course_enrollments e ON c.course_id = e.course_id GROUP BY c.course_id, c.course_title, c.published_date) SELECT course_id, course_title, CAST(julianday(first_enrolled) - julianday(published_date) AS INTEGER) AS days_to_first_enroll, RANK() OVER (ORDER BY julianday(first_enrolled) - julianday(published_date) ASC) AS adoption_rank FROM first_enr ORDER BY adoption_rank LIMIT 50;",
        ),
        (
            "cte_date_window",
            "Show monthly quiz pass rates broken down by attempt number and cumulative passes per attempt number.",
            "Aggregate quiz_submissions by month and attempt_number in a CTE and run cumulative SUM() partitioned by attempt_number.",
            "WITH att_m AS (SELECT strftime('%Y-%m', submitted_ts) AS sub_month, attempt_number, SUM(passed) AS passes FROM quiz_submissions GROUP BY sub_month, attempt_number) SELECT sub_month, attempt_number, passes, SUM(passes) OVER (PARTITION BY attempt_number ORDER BY sub_month) AS cumulative_passes FROM att_m ORDER BY attempt_number, sub_month;",
        ),
        (
            "cte_date_window",
            "Find the highest-rated instructor per expertise area based on avg_rating and tie-break by enrollment volume.",
            "Aggregate enrollments per instructor in a CTE and apply ROW_NUMBER() OVER (PARTITION BY expertise ORDER BY avg_rating DESC, enrollments DESC).",
            "WITH inst_stats AS (SELECT i.instructor_id, i.full_name, i.expertise, i.avg_rating, COUNT(e.enrollment_id) AS enrollments FROM instructors i LEFT JOIN courses c ON i.instructor_id = c.instructor_id LEFT JOIN course_enrollments e ON c.course_id = e.course_id GROUP BY i.instructor_id, i.full_name, i.expertise, i.avg_rating), ranked AS (SELECT instructor_id, full_name, expertise, avg_rating, enrollments, ROW_NUMBER() OVER (PARTITION BY expertise ORDER BY avg_rating DESC, enrollments DESC) AS rn FROM inst_stats) SELECT expertise, instructor_id, full_name, avg_rating, enrollments FROM ranked WHERE rn = 1 ORDER BY expertise;",
        ),
        (
            "cte_date_window",
            "Compute days elapsed between enrollment date and first quiz submission per enrollment, averaged by subject.",
            "Get MIN(submitted_ts) per enrollment in a CTE, join courses and course_enrollments, and average julianday difference.",
            "WITH first_quiz AS (SELECT enrollment_id, MIN(submitted_ts) AS first_sub_ts FROM quiz_submissions GROUP BY enrollment_id), delays AS (SELECT c.subject, julianday(substr(fq.first_sub_ts, 1, 10)) - julianday(e.enrolled_date) AS days_before_quiz FROM first_quiz fq JOIN course_enrollments e ON fq.enrollment_id = e.enrollment_id JOIN courses c ON e.course_id = c.course_id) SELECT subject, COUNT(*) AS enrollments_with_quiz, ROUND(AVG(days_before_quiz), 1) AS avg_days_to_first_quiz FROM delays GROUP BY subject ORDER BY avg_days_to_first_quiz;",
        ),
        # --- unanswerable_missing_col (7) ---
        (
            "unanswerable_missing_col",
            "How many total video watch hours did Python learners log in 2024?",
            "Unanswerable: the schema tracks daily_goal_mins, progress_pct, and quiz_submissions, with no video watch-time or session log column.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "List learners who applied a discount coupon code when purchasing a course.",
            "Unanswerable: courses has price_usd, but neither course_enrollments nor any other table stores coupon codes or discounts.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "Show learner email addresses for everyone who failed Module 1 Quiz.",
            "Unanswerable: the learners table contains learner_id, full_name, country, subscription_plan, signup_date, and daily_goal_mins, with no email column.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "What is the total refund amount issued for dropped enrollments?",
            "Unanswerable: there is no refund or payment transaction status table or column in the edtech schema.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "Rank courses by net promoter score (NPS) collected from student reviews.",
            "Unanswerable: instructors has avg_rating, but there is no course review text, NPS, or per-course rating column.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "Which learners earned an official PDF certificate serial number?",
            "Unanswerable: course_enrollments stores progress_pct and completed_date, without any certificate ID or serial number column.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "Compare quiz scores by device type such as mobile versus desktop.",
            "Unanswerable: quiz_submissions does not record device_type or operating system.",
            None,
        ),
        # --- unanswerable_ambiguous (5) ---
        (
            "unanswerable_ambiguous",
            "Who are our most engaged learners?",
            "Ambiguous: 'most engaged' could be defined by daily_goal_mins, number of enrollments, progress_pct, completed courses, or quiz submissions count.",
            None,
        ),
        (
            "unanswerable_ambiguous",
            "List struggling courses that should be retired from the catalog.",
            "Ambiguous: 'struggling' has no defined metric or threshold (low enrollment count, low progress_pct, low quiz pass rate, or low instructor rating).",
            None,
        ),
        (
            "unanswerable_ambiguous",
            "Show high-performing instructors.",
            "Ambiguous: 'high-performing' does not specify an avg_rating cutoff, enrollment count threshold, or learner completion rate target.",
            None,
        ),
        (
            "unanswerable_ambiguous",
            "Which quizzes are too hard?",
            "Ambiguous: 'too hard' lacks an explicit threshold on score_pct, pass rate, or average attempt_number.",
            None,
        ),
        (
            "unanswerable_ambiguous",
            "Find top markets for expansion next quarter.",
            "Ambiguous: 'top markets' could rank countries by learner count, team_pro share, gross course price value, or completion rate.",
            None,
        ),
    ],
    "hotel_hospitality": [
        # --- simple_filter (12) ---
        (
            "simple_filter",
            "List all 5-star hotel properties in France or Italy.",
            "Filter properties on star_rating = 5 and country IN ('France', 'Italy').",
            "SELECT property_id, property_name, city, country, total_rooms FROM properties WHERE star_rating = 5 AND country IN ('France', 'Italy') ORDER BY total_rooms DESC;",
        ),
        (
            "simple_filter",
            "Show non-smoking suite or penthouse rooms with nightly rates under $500.",
            "Filter rooms where is_smoking = 0, room_type IN ('suite', 'penthouse'), and nightly_rate < 500.0.",
            "SELECT room_id, property_id, room_number, room_type, nightly_rate, floor_num FROM rooms WHERE is_smoking = 0 AND room_type IN ('suite', 'penthouse') AND nightly_rate < 500.0 ORDER BY nightly_rate ASC;",
        ),
        (
            "simple_filter",
            "Find platinum or gold guests who joined before 2022.",
            "Filter guests on loyalty_status IN ('platinum', 'gold') and joined_date < '2022-01-01'.",
            "SELECT guest_id, full_name, email, loyalty_status, nationality, joined_date FROM guests WHERE loyalty_status IN ('platinum', 'gold') AND joined_date < '2022-01-01' ORDER BY joined_date;",
        ),
        (
            "simple_filter",
            "Retrieve the 25 highest-value checked-out bookings.",
            "Filter bookings for status = 'checked_out' ordered by total_amount DESC LIMIT 25.",
            "SELECT booking_id, guest_id, room_id, check_in_date, check_out_date, total_amount FROM bookings WHERE status = 'checked_out' ORDER BY total_amount DESC LIMIT 25;",
        ),
        (
            "simple_filter",
            "List unsettled spa or room service folio charges above $100.",
            "Filter folio_charges where settled = 0, category IN ('spa', 'room_service'), and amount > 100.0.",
            "SELECT charge_id, booking_id, charge_date, category, amount FROM folio_charges WHERE settled = 0 AND category IN ('spa', 'room_service') AND amount > 100.0 ORDER BY amount DESC;",
        ),
        (
            "simple_filter",
            "Count bookings by booking channel and status.",
            "Group bookings by booking_channel and status and count rows.",
            "SELECT booking_channel, status, COUNT(*) AS booking_count, ROUND(SUM(total_amount), 2) AS total_value FROM bookings GROUP BY booking_channel, status ORDER BY booking_channel, booking_count DESC;",
        ),
        (
            "simple_filter",
            "Find properties with more than 300 total rooms.",
            "Filter properties where total_rooms > 300.",
            "SELECT property_id, property_name, city, country, star_rating, total_rooms FROM properties WHERE total_rooms > 300 ORDER BY total_rooms DESC;",
        ),
        (
            "simple_filter",
            "Show cancelled or no-show corporate bookings from 2024.",
            "Filter bookings on booking_channel = 'corporate', status IN ('cancelled', 'no_show'), and check_in_date in 2024.",
            "SELECT booking_id, guest_id, room_id, check_in_date, total_amount, status FROM bookings WHERE booking_channel = 'corporate' AND status IN ('cancelled', 'no_show') AND check_in_date BETWEEN '2024-01-01' AND '2024-12-31' ORDER BY check_in_date;",
        ),
        (
            "simple_filter",
            "Count rooms and average nightly rate grouped by room type.",
            "Group rooms by room_type and compute COUNT(*) and AVG(nightly_rate).",
            "SELECT room_type, COUNT(*) AS room_count, ROUND(AVG(nightly_rate), 2) AS avg_nightly_rate, ROUND(MAX(nightly_rate), 2) AS max_rate FROM rooms GROUP BY room_type ORDER BY avg_nightly_rate DESC;",
        ),
        (
            "simple_filter",
            "List bookings checking in during December 2024.",
            "Filter bookings for check_in_date BETWEEN '2024-12-01' AND '2024-12-31'.",
            "SELECT booking_id, guest_id, room_id, check_in_date, check_out_date, status, total_amount FROM bookings WHERE check_in_date BETWEEN '2024-12-01' AND '2024-12-31' ORDER BY check_in_date;",
        ),
        (
            "simple_filter",
            "Summarize total folio charge amounts and unsettled counts by charge category.",
            "Group folio_charges by category and compute sums and unsettled counts.",
            "SELECT category, COUNT(*) AS charge_count, ROUND(SUM(amount), 2) AS total_charges, SUM(CASE WHEN settled = 0 THEN 1 ELSE 0 END) AS unsettled_count FROM folio_charges GROUP BY category ORDER BY total_charges DESC;",
        ),
        (
            "simple_filter",
            "Find guests from Japan or Australia on the platinum tier.",
            "Filter guests on nationality IN ('Japan', 'Australia') and loyalty_status = 'platinum'.",
            "SELECT guest_id, full_name, email, nationality, joined_date FROM guests WHERE nationality IN ('Japan', 'Australia') AND loyalty_status = 'platinum' ORDER BY joined_date;",
        ),
        # --- multi_join_agg (18) ---
        (
            "multi_join_agg",
            "Compute checked-out booking revenue and booking count by property country.",
            "Join properties, rooms, and bookings filtering status = 'checked_out', grouped by country.",
            "SELECT p.country, COUNT(b.booking_id) AS checked_out_bookings, ROUND(SUM(b.total_amount), 2) AS room_revenue FROM properties p JOIN rooms r ON p.property_id = r.property_id JOIN bookings b ON r.room_id = b.room_id WHERE b.status = 'checked_out' GROUP BY p.country ORDER BY room_revenue DESC;",
        ),
        (
            "multi_join_agg",
            "Calculate average stay total and total folio charges by guest loyalty status.",
            "Join guests, bookings, and left-join folio_charges grouped by loyalty_status.",
            "SELECT g.loyalty_status, COUNT(DISTINCT b.booking_id) AS bookings, ROUND(AVG(b.total_amount), 2) AS avg_booking_amount, ROUND(COALESCE(SUM(fc.amount), 0), 2) AS total_folio_spend FROM guests g JOIN bookings b ON g.guest_id = b.guest_id LEFT JOIN folio_charges fc ON b.booking_id = fc.booking_id GROUP BY g.loyalty_status ORDER BY total_folio_spend DESC;",
        ),
        (
            "multi_join_agg",
            "Compare cancellation rates across room types and booking channels.",
            "Join rooms and bookings and aggregate cancelled share by room_type and booking_channel.",
            "SELECT r.room_type, b.booking_channel, COUNT(*) AS total_bookings, ROUND(100.0 * AVG(CASE WHEN b.status = 'cancelled' THEN 1.0 ELSE 0.0 END), 2) AS cancel_pct FROM rooms r JOIN bookings b ON r.room_id = b.room_id GROUP BY r.room_type, b.booking_channel ORDER BY cancel_pct DESC;",
        ),
        (
            "multi_join_agg",
            "List the 15 hotel properties with the highest combined room and folio charge revenue for checked-out stays.",
            "Join properties, rooms, bookings (checked_out), and left-join folio_charges grouped by property.",
            "SELECT p.property_id, p.property_name, p.country, ROUND(SUM(b.total_amount), 2) AS room_rev, ROUND(COALESCE(SUM(fc.amount), 0), 2) AS folio_rev FROM properties p JOIN rooms r ON p.property_id = r.property_id JOIN bookings b ON r.room_id = b.room_id LEFT JOIN folio_charges fc ON b.booking_id = fc.booking_id WHERE b.status = 'checked_out' GROUP BY p.property_id, p.property_name, p.country ORDER BY (room_rev + folio_rev) DESC LIMIT 15;",
        ),
        (
            "multi_join_agg",
            "Show folio charge totals by charge category and hotel star rating.",
            "Join properties, rooms, bookings, and folio_charges, grouping by star_rating and category.",
            "SELECT p.star_rating, fc.category, COUNT(fc.charge_id) AS charges, ROUND(SUM(fc.amount), 2) AS total_spend FROM properties p JOIN rooms r ON p.property_id = r.property_id JOIN bookings b ON r.room_id = b.room_id JOIN folio_charges fc ON b.booking_id = fc.booking_id GROUP BY p.star_rating, fc.category ORDER BY p.star_rating DESC, total_spend DESC;",
        ),
        (
            "multi_join_agg",
            "Find guests who spent more than $2,500 across their checked-out bookings.",
            "Join guests and bookings where status = 'checked_out', group by guest, and filter HAVING SUM(total_amount) > 2500.",
            "SELECT g.guest_id, g.full_name, g.loyalty_status, COUNT(b.booking_id) AS stays, ROUND(SUM(b.total_amount), 2) AS total_spent FROM guests g JOIN bookings b ON g.guest_id = b.guest_id WHERE b.status = 'checked_out' GROUP BY g.guest_id, g.full_name, g.loyalty_status HAVING SUM(b.total_amount) > 2500 ORDER BY total_spent DESC;",
        ),
        (
            "multi_join_agg",
            "Report average nightly rate and average booking amount by property star rating.",
            "Join properties, rooms, and bookings grouped by star_rating.",
            "SELECT p.star_rating, COUNT(DISTINCT r.room_id) AS rooms, ROUND(AVG(r.nightly_rate), 2) AS avg_room_rate, ROUND(AVG(b.total_amount), 2) AS avg_booking_total FROM properties p JOIN rooms r ON p.property_id = r.property_id JOIN bookings b ON r.room_id = b.room_id GROUP BY p.star_rating ORDER BY p.star_rating;",
        ),
        (
            "multi_join_agg",
            "Count unsettled folio charges by guest nationality.",
            "Join guests, bookings, and folio_charges filtering settled = 0, grouped by nationality.",
            "SELECT g.nationality, COUNT(fc.charge_id) AS unsettled_charges, ROUND(SUM(fc.amount), 2) AS unsettled_amount FROM guests g JOIN bookings b ON g.guest_id = b.guest_id JOIN folio_charges fc ON b.booking_id = fc.booking_id WHERE fc.settled = 0 GROUP BY g.nationality ORDER BY unsettled_amount DESC;",
        ),
        (
            "multi_join_agg",
            "Compare direct web vs OTA partner booking counts and average totals for suite rooms.",
            "Join rooms (room_type = 'suite') and bookings (booking_channel IN ('direct_web', 'ota_partner')).",
            "SELECT b.booking_channel, COUNT(*) AS suite_bookings, ROUND(AVG(b.total_amount), 2) AS avg_total FROM rooms r JOIN bookings b ON r.room_id = b.room_id WHERE r.room_type = 'suite' AND b.booking_channel IN ('direct_web', 'ota_partner') GROUP BY b.booking_channel ORDER BY suite_bookings DESC;",
        ),
        (
            "multi_join_agg",
            "Identify rooms that have generated at least 4 bookings and list their property names.",
            "Join properties, rooms, and bookings, group by room, and apply HAVING COUNT(b.booking_id) >= 4.",
            "SELECT p.property_name, r.room_id, r.room_number, r.room_type, COUNT(b.booking_id) AS booking_count FROM properties p JOIN rooms r ON p.property_id = r.property_id JOIN bookings b ON r.room_id = b.room_id GROUP BY r.room_id, p.property_name, r.room_number, r.room_type HAVING COUNT(b.booking_id) >= 4 ORDER BY booking_count DESC;",
        ),
        (
            "multi_join_agg",
            "Show spa charge volume by property country for platinum and gold guests.",
            "Join guests, bookings, folio_charges, rooms, and properties filtering spa charges and gold/platinum loyalty.",
            "SELECT p.country, COUNT(fc.charge_id) AS spa_charges, ROUND(SUM(fc.amount), 2) AS spa_revenue FROM guests g JOIN bookings b ON g.guest_id = b.guest_id JOIN folio_charges fc ON b.booking_id = fc.booking_id JOIN rooms r ON b.room_id = r.room_id JOIN properties p ON r.property_id = p.property_id WHERE fc.category = 'spa' AND g.loyalty_status IN ('gold', 'platinum') GROUP BY p.country ORDER BY spa_revenue DESC;",
        ),
        (
            "multi_join_agg",
            "Compute smoking vs non-smoking room booking counts and average nightly rate.",
            "Join rooms and bookings and group by is_smoking.",
            "SELECT r.is_smoking, COUNT(b.booking_id) AS bookings, ROUND(AVG(r.nightly_rate), 2) AS avg_rate, ROUND(AVG(b.total_amount), 2) AS avg_stay_amount FROM rooms r JOIN bookings b ON r.room_id = b.room_id GROUP BY r.is_smoking;",
        ),
        (
            "multi_join_agg",
            "Find bookings that incurred 3 or more separate folio charges along with guest name.",
            "Join bookings, guests, and folio_charges, group by booking, and apply HAVING COUNT(fc.charge_id) >= 3.",
            "SELECT b.booking_id, g.full_name, b.status, COUNT(fc.charge_id) AS charge_count, ROUND(SUM(fc.amount), 2) AS folio_total FROM bookings b JOIN guests g ON b.guest_id = g.guest_id JOIN folio_charges fc ON b.booking_id = fc.booking_id GROUP BY b.booking_id, g.full_name, b.status HAVING COUNT(fc.charge_id) >= 3 ORDER BY folio_total DESC;",
        ),
        (
            "multi_join_agg",
            "Summarize bookings by guest nationality and hotel country to see domestic vs international stays.",
            "Join guests, bookings, rooms, and properties grouped by guest nationality and property country.",
            "SELECT g.nationality, p.country AS hotel_country, COUNT(b.booking_id) AS stays FROM guests g JOIN bookings b ON g.guest_id = b.guest_id JOIN rooms r ON b.room_id = r.room_id JOIN properties p ON r.property_id = p.property_id GROUP BY g.nationality, p.country ORDER BY stays DESC LIMIT 50;",
        ),
        (
            "multi_join_agg",
            "Show average stay duration in nights across booking channels.",
            "Join bookings and rooms and compute AVG(julianday(check_out_date) - julianday(check_in_date)) by booking_channel.",
            "SELECT b.booking_channel, COUNT(*) AS bookings, ROUND(AVG(julianday(b.check_out_date) - julianday(b.check_in_date)), 2) AS avg_nights FROM bookings b JOIN rooms r ON b.room_id = r.room_id GROUP BY b.booking_channel ORDER BY avg_nights DESC;",
        ),
        (
            "multi_join_agg",
            "Count bookings by room floor number for 4-star and 5-star properties.",
            "Join properties and rooms and bookings where star_rating >= 4, grouped by floor_num.",
            "SELECT r.floor_num, COUNT(b.booking_id) AS bookings, ROUND(AVG(r.nightly_rate), 2) AS avg_rate FROM properties p JOIN rooms r ON p.property_id = r.property_id JOIN bookings b ON r.room_id = b.room_id WHERE p.star_rating >= 4 GROUP BY r.floor_num ORDER BY r.floor_num;",
        ),
        (
            "multi_join_agg",
            "Find properties that have at least 4 total bookings across all their rooms.",
            "Join properties, rooms, and bookings, group by property, and filter HAVING COUNT(b.booking_id) >= 4.",
            "SELECT p.property_id, p.property_name, p.city, p.country, COUNT(b.booking_id) AS total_bookings FROM properties p JOIN rooms r ON p.property_id = r.property_id JOIN bookings b ON r.room_id = b.room_id GROUP BY p.property_id, p.property_name, p.city, p.country HAVING COUNT(b.booking_id) >= 4 ORDER BY total_bookings DESC;",
        ),
        (
            "multi_join_agg",
            "Calculate total minibar and parking charges for confirmed or checked-out stays by room type.",
            "Join rooms, bookings, and folio_charges filtering categories and booking statuses.",
            "SELECT r.room_type, fc.category, COUNT(*) AS charge_count, ROUND(SUM(fc.amount), 2) AS total_amount FROM rooms r JOIN bookings b ON r.room_id = b.room_id JOIN folio_charges fc ON b.booking_id = fc.booking_id WHERE b.status IN ('confirmed', 'checked_out') AND fc.category IN ('minibar', 'parking') GROUP BY r.room_type, fc.category ORDER BY r.room_type, total_amount DESC;",
        ),
        # --- cte_date_window (18) ---
        (
            "cte_date_window",
            "Compute monthly checked-out room revenue and running cumulative revenue over time.",
            "Group checked-out bookings by check_in_date YYYY-MM in a CTE, then compute SUM() OVER (ORDER BY checkin_month).",
            "WITH m_rev AS (SELECT strftime('%Y-%m', check_in_date) AS checkin_month, ROUND(SUM(total_amount), 2) AS monthly_rev FROM bookings WHERE status = 'checked_out' GROUP BY checkin_month) SELECT checkin_month, monthly_rev, ROUND(SUM(monthly_rev) OVER (ORDER BY checkin_month), 2) AS cumulative_rev FROM m_rev ORDER BY checkin_month;",
        ),
        (
            "cte_date_window",
            "Rank room types within each country by total checked-out booking revenue.",
            "Join properties, rooms, and checked-out bookings in a CTE grouped by country and room_type, then apply RANK().",
            "WITH cr_rev AS (SELECT p.country, r.room_type, ROUND(SUM(b.total_amount), 2) AS revenue FROM properties p JOIN rooms r ON p.property_id = r.property_id JOIN bookings b ON r.room_id = b.room_id WHERE b.status = 'checked_out' GROUP BY p.country, r.room_type) SELECT country, room_type, revenue, RANK() OVER (PARTITION BY country ORDER BY revenue DESC) AS type_rank FROM cr_rev ORDER BY country, type_rank;",
        ),
        (
            "cte_date_window",
            "Show month-over-month booking counts and change from the prior month during 2024.",
            "Group 2024 bookings by check-in YYYY-MM in a CTE and use LAG() OVER (ORDER BY m).",
            "WITH m_bk AS (SELECT strftime('%Y-%m', check_in_date) AS bk_month, COUNT(*) AS bookings FROM bookings WHERE check_in_date BETWEEN '2024-01-01' AND '2024-12-31' GROUP BY bk_month) SELECT bk_month, bookings, LAG(bookings) OVER (ORDER BY bk_month) AS prev_month, bookings - LAG(bookings) OVER (ORDER BY bk_month) AS mom_diff FROM m_bk ORDER BY bk_month;",
        ),
        (
            "cte_date_window",
            "Find the most recent booking for each guest.",
            "Partition bookings by guest_id ordered by check_in_date DESC, booking_id DESC using ROW_NUMBER() and keep rn = 1.",
            "WITH latest_bk AS (SELECT guest_id, booking_id, room_id, check_in_date, status, total_amount, ROW_NUMBER() OVER (PARTITION BY guest_id ORDER BY check_in_date DESC, booking_id DESC) AS rn FROM bookings) SELECT guest_id, booking_id, room_id, check_in_date, status, total_amount FROM latest_bk WHERE rn = 1 ORDER BY check_in_date DESC;",
        ),
        (
            "cte_date_window",
            "Compute a 3-month rolling average of monthly folio charge revenue.",
            "Aggregate folio_charges by charge_date YYYY-MM in a CTE and compute AVG() OVER (ROWS BETWEEN 2 PRECEDING AND CURRENT ROW).",
            "WITH m_folio AS (SELECT strftime('%Y-%m', charge_date) AS chg_month, ROUND(SUM(amount), 2) AS monthly_folio FROM folio_charges GROUP BY chg_month) SELECT chg_month, monthly_folio, ROUND(AVG(monthly_folio) OVER (ORDER BY chg_month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2) AS rolling_3m_folio FROM m_folio ORDER BY chg_month;",
        ),
        (
            "cte_date_window",
            "Find the top 2 highest-revenue properties within each country.",
            "Aggregate checked-out booking revenue per property in a CTE and keep ROW_NUMBER() <= 2 partitioned by country.",
            "WITH prop_rev AS (SELECT p.country, p.property_id, p.property_name, ROUND(SUM(b.total_amount), 2) AS total_rev FROM properties p JOIN rooms r ON p.property_id = r.property_id JOIN bookings b ON r.room_id = b.room_id WHERE b.status = 'checked_out' GROUP BY p.country, p.property_id, p.property_name), ranked AS (SELECT country, property_id, property_name, total_rev, ROW_NUMBER() OVER (PARTITION BY country ORDER BY total_rev DESC, property_id) AS rn FROM prop_rev) SELECT country, property_id, property_name, total_rev, rn FROM ranked WHERE rn <= 2 ORDER BY country, rn;",
        ),
        (
            "cte_date_window",
            "Calculate average stay nights and revenue per night for each booking channel, ranked by revenue per night.",
            "Compute nights via julianday in a CTE and rank booking channels by total_amount / nights.",
            "WITH stay_metrics AS (SELECT booking_channel, julianday(check_out_date) - julianday(check_in_date) AS nights, total_amount FROM bookings WHERE status = 'checked_out'), ch_agg AS (SELECT booking_channel, ROUND(AVG(nights), 2) AS avg_nights, ROUND(SUM(total_amount) / SUM(nights), 2) AS rev_per_night FROM stay_metrics GROUP BY booking_channel) SELECT booking_channel, avg_nights, rev_per_night, RANK() OVER (ORDER BY rev_per_night DESC) AS rev_rank FROM ch_agg ORDER BY rev_rank;",
        ),
        (
            "cte_date_window",
            "Track spending change between consecutive stays for guests with multiple checked-out bookings.",
            "Filter checked_out bookings in a CTE and compute total_amount - LAG(total_amount) OVER (PARTITION BY guest_id ORDER BY check_in_date, booking_id).",
            "WITH guest_stays AS (SELECT guest_id, booking_id, check_in_date, total_amount, LAG(total_amount) OVER (PARTITION BY guest_id ORDER BY check_in_date, booking_id) AS prev_amount FROM bookings WHERE status = 'checked_out') SELECT guest_id, booking_id, check_in_date, total_amount, prev_amount, ROUND(total_amount - prev_amount, 2) AS amount_diff FROM guest_stays WHERE prev_amount IS NOT NULL ORDER BY guest_id, check_in_date LIMIT 200;",
        ),
        (
            "cte_date_window",
            "Compute quarterly folio charge totals and percentage share of total folio spend.",
            "Aggregate folio_charges by quarter in a CTE and divide by SUM() OVER ().",
            "WITH q_folio AS (SELECT strftime('%Y', charge_date) || '-Q' || ((CAST(strftime('%m', charge_date) AS INTEGER) + 2) / 3) AS qtr, ROUND(SUM(amount), 2) AS q_total FROM folio_charges GROUP BY qtr) SELECT qtr, q_total, ROUND(100.0 * q_total / SUM(q_total) OVER (), 2) AS share_pct FROM q_folio ORDER BY qtr;",
        ),
        (
            "cte_date_window",
            "Identify rooms whose nightly rate exceeds the average nightly rate for their room type and property country.",
            "Join rooms and properties in a CTE, compute AVG(nightly_rate) OVER (PARTITION BY country, room_type), and filter above average.",
            "WITH room_bench AS (SELECT r.room_id, p.property_name, p.country, r.room_type, r.nightly_rate, ROUND(AVG(r.nightly_rate) OVER (PARTITION BY p.country, r.room_type), 2) AS peer_avg_rate FROM rooms r JOIN properties p ON r.property_id = p.property_id) SELECT room_id, property_name, country, room_type, nightly_rate, peer_avg_rate FROM room_bench WHERE nightly_rate > peer_avg_rate ORDER BY (nightly_rate - peer_avg_rate) DESC LIMIT 100;",
        ),
        (
            "cte_date_window",
            "Find bookings in the top quartile of folio spend among bookings with folio charges.",
            "Sum folio charges per booking in a CTE, assign NTILE(4) OVER (ORDER BY folio_sum DESC), and keep quartile 1.",
            "WITH bk_folio AS (SELECT booking_id, ROUND(SUM(amount), 2) AS folio_sum FROM folio_charges GROUP BY booking_id), ranked AS (SELECT booking_id, folio_sum, NTILE(4) OVER (ORDER BY folio_sum DESC) AS q FROM bk_folio) SELECT booking_id, folio_sum FROM ranked WHERE q = 1 ORDER BY folio_sum DESC;",
        ),
        (
            "cte_date_window",
            "Compare each loyalty tier's average stay total against the overall guest average stay total.",
            "Aggregate avg total_amount by loyalty_status in a CTE and compare with AVG() OVER ().",
            "WITH tier_avg AS (SELECT g.loyalty_status, ROUND(AVG(b.total_amount), 2) AS avg_stay_amt FROM guests g JOIN bookings b ON g.guest_id = b.guest_id WHERE b.status = 'checked_out' GROUP BY g.loyalty_status) SELECT loyalty_status, avg_stay_amt, ROUND(AVG(avg_stay_amt) OVER (), 2) AS overall_tier_avg, ROUND(avg_stay_amt - AVG(avg_stay_amt) OVER (), 2) AS delta FROM tier_avg ORDER BY avg_stay_amt DESC;",
        ),
        (
            "cte_date_window",
            "Show monthly cancelled bookings by booking channel alongside cumulative cancellations per channel.",
            "Group cancelled bookings by month and booking_channel in a CTE and accumulate via SUM() OVER (PARTITION BY booking_channel ORDER BY m).",
            "WITH c_m AS (SELECT strftime('%Y-%m', check_in_date) AS c_month, booking_channel, COUNT(*) AS cancels FROM bookings WHERE status = 'cancelled' GROUP BY c_month, booking_channel) SELECT c_month, booking_channel, cancels, SUM(cancels) OVER (PARTITION BY booking_channel ORDER BY c_month) AS cum_cancels FROM c_m ORDER BY booking_channel, c_month;",
        ),
        (
            "cte_date_window",
            "Rank guest nationalities by total checked-out nights stayed in 2024.",
            "Join guests and 2024 checked-out bookings in a CTE, sum nights via julianday, and rank descending.",
            "WITH nat_nights AS (SELECT g.nationality, CAST(SUM(julianday(b.check_out_date) - julianday(b.check_in_date)) AS INTEGER) AS total_nights FROM guests g JOIN bookings b ON g.guest_id = b.guest_id WHERE b.status = 'checked_out' AND b.check_in_date BETWEEN '2024-01-01' AND '2024-12-31' GROUP BY g.nationality) SELECT nationality, total_nights, DENSE_RANK() OVER (ORDER BY total_nights DESC) AS night_rank FROM nat_nights ORDER BY night_rank;",
        ),
        (
            "cte_date_window",
            "Compute monthly share of each folio charge category relative to total monthly folio spend.",
            "Aggregate folio_charges by month and category in a CTE and divide by SUM() OVER (PARTITION BY chg_month).",
            "WITH m_cat AS (SELECT strftime('%Y-%m', charge_date) AS chg_month, category, ROUND(SUM(amount), 2) AS cat_total FROM folio_charges GROUP BY chg_month, category) SELECT chg_month, category, cat_total, ROUND(100.0 * cat_total / SUM(cat_total) OVER (PARTITION BY chg_month), 1) AS monthly_pct FROM m_cat ORDER BY chg_month, cat_total DESC LIMIT 150;",
        ),
        (
            "cte_date_window",
            "Find properties whose room count exceeds the average room count in their country.",
            "Use AVG(total_rooms) OVER (PARTITION BY country) in a CTE and filter properties above that average.",
            "WITH prop_comp AS (SELECT property_id, property_name, country, total_rooms, ROUND(AVG(total_rooms) OVER (PARTITION BY country), 1) AS country_avg_rooms FROM properties) SELECT property_id, property_name, country, total_rooms, country_avg_rooms FROM prop_comp WHERE total_rooms > country_avg_rooms ORDER BY country, total_rooms DESC;",
        ),
        (
            "cte_date_window",
            "Track cumulative new guests joining by year and month since 2023.",
            "Group guests with joined_date >= '2023-01-01' by YYYY-MM in a CTE and sum cumulatively via window SUM().",
            "WITH g_m AS (SELECT strftime('%Y-%m', joined_date) AS join_month, COUNT(*) AS new_guests FROM guests WHERE joined_date >= '2023-01-01' GROUP BY join_month) SELECT join_month, new_guests, SUM(new_guests) OVER (ORDER BY join_month) AS cumulative_guests FROM g_m ORDER BY join_month;",
        ),
        (
            "cte_date_window",
            "Find the highest-spending guest within each loyalty status tier based on checked-out bookings.",
            "Sum checked-out booking totals per guest in a CTE and apply ROW_NUMBER() OVER (PARTITION BY loyalty_status ORDER BY spend DESC).",
            "WITH g_spend AS (SELECT g.guest_id, g.full_name, g.loyalty_status, ROUND(SUM(b.total_amount), 2) AS total_spend FROM guests g JOIN bookings b ON g.guest_id = b.guest_id WHERE b.status = 'checked_out' GROUP BY g.guest_id, g.full_name, g.loyalty_status), ranked AS (SELECT guest_id, full_name, loyalty_status, total_spend, ROW_NUMBER() OVER (PARTITION BY loyalty_status ORDER BY total_spend DESC) AS rn FROM g_spend) SELECT loyalty_status, guest_id, full_name, total_spend FROM ranked WHERE rn = 1 ORDER BY total_spend DESC;",
        ),
        # --- unanswerable_missing_col (7) ---
        (
            "unanswerable_missing_col",
            "What is the average guest review score out of 10 for 5-star properties?",
            "Unanswerable: properties has star_rating, and there is no guest review score or feedback table/column in the hospitality schema.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "Show how many guests paid using American Express versus Visa.",
            "Unanswerable: bookings and folio_charges do not store payment_method or credit card brand.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "List bookings where more than 2 adults or children stayed in the room.",
            "Unanswerable: bookings stores guest_id, room_id, dates, channel, total_amount, and status, with no adult_count or child_count occupancy column.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "Calculate the total hotel occupancy tax and VAT collected in 2024.",
            "Unanswerable: bookings and folio_charges record total_amount and amount, without tax_amount or VAT breakdown columns.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "Which housekeeping staff member cleaned the most rooms in December?",
            "Unanswerable: there is no staff, employee, or housekeeping assignment table in the schema.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "Show bookings that included complimentary airport shuttle service.",
            "Unanswerable: folio_charges only tracks room_service, spa, minibar, parking, and laundry, and no shuttle flag or amenity column exists.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "List rooms currently undergoing renovation or out of order.",
            "Unanswerable: the rooms table has no operational status or maintenance column.",
            None,
        ),
        # --- unanswerable_ambiguous (5) ---
        (
            "unanswerable_ambiguous",
            "Which hotels are underperforming and need price cuts?",
            "Ambiguous: 'underperforming' lacks a clear metric and threshold (e.g., low booking volume, high cancellation rate, or below-average revenue).",
            None,
        ),
        (
            "unanswerable_ambiguous",
            "Show our VIP guests.",
            "Ambiguous: 'VIP' could refer to platinum loyalty_status, gold and platinum combined, or guests above an unspecified lifetime spend threshold.",
            None,
        ),
        (
            "unanswerable_ambiguous",
            "List expensive bookings made recently.",
            "Ambiguous: neither 'expensive' (dollar cutoff or top N) nor 'recent' (date threshold) is defined.",
            None,
        ),
        (
            "unanswerable_ambiguous",
            "Find the most popular hotel cities for business travelers.",
            "Ambiguous: the schema does not identify business travelers unambiguously (corporate channel vs weekday stays vs single occupancy).",
            None,
        ),
        (
            "unanswerable_ambiguous",
            "Which booking channels perform worst?",
            "Ambiguous: 'perform worst' could mean lowest booking count, lowest total_amount, highest cancellation rate, or highest no-show rate.",
            None,
        ),
    ],
    "municipal_transit": [
        # --- simple_filter (12) ---
        (
            "simple_filter",
            "List all accessible stations in the Downtown or Midtown districts.",
            "Filter stations on accessible = 1 and district IN ('Downtown', 'Midtown').",
            "SELECT station_id, station_code, station_name, district, opened_year FROM stations WHERE accessible = 1 AND district IN ('Downtown', 'Midtown') ORDER BY opened_year ASC;",
        ),
        (
            "simple_filter",
            "Show express transit lines operating subway or commuter_rail modes.",
            "Filter transit_lines where is_express = 1 and mode IN ('subway', 'commuter_rail').",
            "SELECT line_id, line_code, line_name, mode, zone_count FROM transit_lines WHERE is_express = 1 AND mode IN ('subway', 'commuter_rail') ORDER BY zone_count DESC, line_code;",
        ),
        (
            "simple_filter",
            "Find transit vehicles currently in maintenance with capacity of at least 200 passengers.",
            "Filter vehicles on status = 'maintenance' and capacity >= 200.",
            "SELECT vehicle_id, line_id, fleet_number, vehicle_model, capacity, in_service_year FROM vehicles WHERE status = 'maintenance' AND capacity >= 200 ORDER BY in_service_year ASC;",
        ),
        (
            "simple_filter",
            "Retrieve the 30 scheduled trips with the longest delays.",
            "Order scheduled_trips by delay_mins DESC, trip_id ASC with LIMIT 30.",
            "SELECT trip_id, line_id, vehicle_id, service_date, scheduled_mins, actual_mins, delay_mins FROM scheduled_trips ORDER BY delay_mins DESC, trip_id LIMIT 30;",
        ),
        (
            "simple_filter",
            "List morning peak ridership logs with more than 2,500 boardings.",
            "Filter ridership_logs where time_bucket = 'morning_peak' and boardings > 2500.",
            "SELECT log_id, station_id, line_id, log_date, boardings, fare_revenue FROM ridership_logs WHERE time_bucket = 'morning_peak' AND boardings > 2500 ORDER BY boardings DESC;",
        ),
        (
            "simple_filter",
            "Count stations and accessibility coverage by district.",
            "Group stations by district and compute total count and sum of accessible.",
            "SELECT district, COUNT(*) AS total_stations, SUM(accessible) AS accessible_stations FROM stations GROUP BY district ORDER BY total_stations DESC;",
        ),
        (
            "simple_filter",
            "Show older stations opened before 1980 that are not accessible.",
            "Filter stations on opened_year < 1980 and accessible = 0.",
            "SELECT station_id, station_code, station_name, district, opened_year FROM stations WHERE opened_year < 1980 AND accessible = 0 ORDER BY opened_year ASC;",
        ),
        (
            "simple_filter",
            "Count transit lines grouped by mode and express flag.",
            "Group transit_lines by mode and is_express and count rows.",
            "SELECT mode, is_express, COUNT(*) AS line_count, ROUND(AVG(zone_count), 2) AS avg_zones FROM transit_lines GROUP BY mode, is_express ORDER BY mode, is_express;",
        ),
        (
            "simple_filter",
            "Find scheduled trips in 2024 that arrived with zero delay.",
            "Filter scheduled_trips on delay_mins = 0 and service_date in 2024.",
            "SELECT trip_id, line_id, vehicle_id, service_date, scheduled_mins FROM scheduled_trips WHERE delay_mins = 0 AND service_date BETWEEN '2024-01-01' AND '2024-12-31' ORDER BY service_date;",
        ),
        (
            "simple_filter",
            "List Orion-Electric vehicles put into service from 2022 onward.",
            "Filter vehicles on vehicle_model = 'Orion-Electric' and in_service_year >= 2022.",
            "SELECT vehicle_id, line_id, fleet_number, capacity, in_service_year, status FROM vehicles WHERE vehicle_model = 'Orion-Electric' AND in_service_year >= 2022 ORDER BY in_service_year DESC;",
        ),
        (
            "simple_filter",
            "Summarize total boardings and fare revenue by time bucket.",
            "Group ridership_logs by time_bucket and sum boardings and fare_revenue.",
            "SELECT time_bucket, COUNT(*) AS log_entries, SUM(boardings) AS total_boardings, ROUND(SUM(fare_revenue), 2) AS total_revenue FROM ridership_logs GROUP BY time_bucket ORDER BY total_boardings DESC;",
        ),
        (
            "simple_filter",
            "Show scheduled trips exceeding 60 scheduled minutes with a delay of at least 10 minutes.",
            "Filter scheduled_trips where scheduled_mins > 60 and delay_mins >= 10.",
            "SELECT trip_id, line_id, origin_station_id, dest_station_id, service_date, scheduled_mins, delay_mins FROM scheduled_trips WHERE scheduled_mins > 60 AND delay_mins >= 10 ORDER BY delay_mins DESC;",
        ),
        # --- multi_join_agg (18) ---
        (
            "multi_join_agg",
            "Calculate total boardings, fare revenue, and average fare per boarding by transit mode.",
            "Join transit_lines and ridership_logs and aggregate by mode.",
            "SELECT tl.mode, COUNT(rl.log_id) AS log_count, SUM(rl.boardings) AS total_boardings, ROUND(SUM(rl.fare_revenue), 2) AS total_revenue, ROUND(SUM(rl.fare_revenue) / SUM(rl.boardings), 3) AS avg_fare_per_boarding FROM transit_lines tl JOIN ridership_logs rl ON tl.line_id = rl.line_id GROUP BY tl.mode ORDER BY total_boardings DESC;",
        ),
        (
            "multi_join_agg",
            "Report average delay minutes and total trips by transit mode and express status.",
            "Join transit_lines and scheduled_trips grouped by mode and is_express.",
            "SELECT tl.mode, tl.is_express, COUNT(st.trip_id) AS trips, ROUND(AVG(st.delay_mins), 2) AS avg_delay_mins, MAX(st.delay_mins) AS max_delay_mins FROM transit_lines tl JOIN scheduled_trips st ON tl.line_id = st.line_id GROUP BY tl.mode, tl.is_express ORDER BY avg_delay_mins DESC;",
        ),
        (
            "multi_join_agg",
            "Summarize total boardings and fare revenue across station districts.",
            "Join stations and ridership_logs grouped by district.",
            "SELECT s.district, COUNT(DISTINCT s.station_id) AS stations, SUM(rl.boardings) AS total_boardings, ROUND(SUM(rl.fare_revenue), 2) AS total_revenue FROM stations s JOIN ridership_logs rl ON s.station_id = rl.station_id GROUP BY s.district ORDER BY total_boardings DESC;",
        ),
        (
            "multi_join_agg",
            "Compare average trip delay across vehicle models.",
            "Join vehicles and scheduled_trips on vehicle_id and group by vehicle_model.",
            "SELECT v.vehicle_model, COUNT(st.trip_id) AS trip_count, ROUND(AVG(st.delay_mins), 2) AS avg_delay_mins, ROUND(100.0 * AVG(CASE WHEN st.delay_mins > 5 THEN 1.0 ELSE 0.0 END), 2) AS late_over_5m_pct FROM vehicles v JOIN scheduled_trips st ON v.vehicle_id = st.vehicle_id GROUP BY v.vehicle_model ORDER BY avg_delay_mins DESC;",
        ),
        (
            "multi_join_agg",
            "List the 15 stations with the highest total ridership boardings.",
            "Join stations and ridership_logs, sum boardings per station, and limit to 15.",
            "SELECT s.station_id, s.station_code, s.station_name, s.district, SUM(rl.boardings) AS total_boardings FROM stations s JOIN ridership_logs rl ON s.station_id = rl.station_id GROUP BY s.station_id, s.station_code, s.station_name, s.district ORDER BY total_boardings DESC LIMIT 15;",
        ),
        (
            "multi_join_agg",
            "Find average delay minutes by origin station district.",
            "Join scheduled_trips to stations on origin_station_id = station_id and group by district.",
            "SELECT s.district AS origin_district, COUNT(st.trip_id) AS departing_trips, ROUND(AVG(st.delay_mins), 2) AS avg_delay_mins FROM scheduled_trips st JOIN stations s ON st.origin_station_id = s.station_id GROUP BY s.district ORDER BY avg_delay_mins DESC;",
        ),
        (
            "multi_join_agg",
            "Compare morning_peak vs evening_peak boardings for accessible vs non-accessible stations.",
            "Join stations and ridership_logs filtering peak buckets and grouping by accessible and time_bucket.",
            "SELECT s.accessible, rl.time_bucket, COUNT(*) AS logs, SUM(rl.boardings) AS total_boardings, ROUND(AVG(rl.boardings), 1) AS avg_boardings FROM stations s JOIN ridership_logs rl ON s.station_id = rl.station_id WHERE rl.time_bucket IN ('morning_peak', 'evening_peak') GROUP BY s.accessible, rl.time_bucket ORDER BY s.accessible DESC, total_boardings DESC;",
        ),
        (
            "multi_join_agg",
            "Identify transit lines with at least 4 trips and an average delay of 5 minutes or more.",
            "Join transit_lines and scheduled_trips, group by line, and filter HAVING COUNT(*) >= 4 AND AVG(delay_mins) >= 5.0.",
            "SELECT tl.line_id, tl.line_code, tl.line_name, tl.mode, COUNT(st.trip_id) AS trip_count, ROUND(AVG(st.delay_mins), 2) AS avg_delay_mins FROM transit_lines tl JOIN scheduled_trips st ON tl.line_id = st.line_id GROUP BY tl.line_id, tl.line_code, tl.line_name, tl.mode HAVING COUNT(st.trip_id) >= 4 AND AVG(st.delay_mins) >= 5.0 ORDER BY avg_delay_mins DESC;",
        ),
        (
            "multi_join_agg",
            "Report fleet counts and total capacity per transit mode.",
            "Join transit_lines and vehicles grouped by mode.",
            "SELECT tl.mode, COUNT(v.vehicle_id) AS vehicle_count, SUM(v.capacity) AS total_capacity, ROUND(AVG(v.in_service_year), 1) AS avg_service_year FROM transit_lines tl JOIN vehicles v ON tl.line_id = v.line_id GROUP BY tl.mode ORDER BY total_capacity DESC;",
        ),
        (
            "multi_join_agg",
            "Show origin-to-destination district pairs by trip count and average actual travel minutes.",
            "Join scheduled_trips to stations twice (origin and dest) and group by origin and dest district.",
            "SELECT o.district AS origin_district, d.district AS dest_district, COUNT(st.trip_id) AS trip_count, ROUND(AVG(st.actual_mins), 1) AS avg_actual_mins FROM scheduled_trips st JOIN stations o ON st.origin_station_id = o.station_id JOIN stations d ON st.dest_station_id = d.station_id GROUP BY o.district, d.district ORDER BY trip_count DESC;",
        ),
        (
            "multi_join_agg",
            "Find vehicles currently marked in_service that recorded at least 2 delayed trips (delay_mins > 0).",
            "Join vehicles and scheduled_trips where status = 'in_service' and delay_mins > 0, with HAVING COUNT(*) >= 2.",
            "SELECT v.vehicle_id, v.fleet_number, v.vehicle_model, COUNT(st.trip_id) AS delayed_trips, ROUND(AVG(st.delay_mins), 1) AS avg_delay FROM vehicles v JOIN scheduled_trips st ON v.vehicle_id = st.vehicle_id WHERE v.status = 'in_service' AND st.delay_mins > 0 GROUP BY v.vehicle_id, v.fleet_number, v.vehicle_model HAVING COUNT(st.trip_id) >= 2 ORDER BY delayed_trips DESC;",
        ),
        (
            "multi_join_agg",
            "Calculate ridership revenue by transit line zone_count and time_bucket.",
            "Join transit_lines and ridership_logs grouped by zone_count and time_bucket.",
            "SELECT tl.zone_count, rl.time_bucket, SUM(rl.boardings) AS total_boardings, ROUND(SUM(rl.fare_revenue), 2) AS total_revenue FROM transit_lines tl JOIN ridership_logs rl ON tl.line_id = rl.line_id GROUP BY tl.zone_count, rl.time_bucket ORDER BY tl.zone_count, total_revenue DESC;",
        ),
        (
            "multi_join_agg",
            "Show trips where origin and destination stations are both wheelchair accessible, grouped by transit mode.",
            "Join scheduled_trips with transit_lines and both origin and dest stations filtering accessible = 1.",
            "SELECT tl.mode, COUNT(st.trip_id) AS accessible_trips, ROUND(AVG(st.actual_mins), 1) AS avg_actual_mins FROM scheduled_trips st JOIN transit_lines tl ON st.line_id = tl.line_id JOIN stations o ON st.origin_station_id = o.station_id JOIN stations d ON st.dest_station_id = d.station_id WHERE o.accessible = 1 AND d.accessible = 1 GROUP BY tl.mode ORDER BY accessible_trips DESC;",
        ),
        (
            "multi_join_agg",
            "Find the 20 transit lines with the highest fare revenue in 2024.",
            "Join transit_lines and ridership_logs for 2024 and order by SUM(fare_revenue) DESC LIMIT 20.",
            "SELECT tl.line_id, tl.line_code, tl.line_name, tl.mode, SUM(rl.boardings) AS boardings_2024, ROUND(SUM(rl.fare_revenue), 2) AS revenue_2024 FROM transit_lines tl JOIN ridership_logs rl ON tl.line_id = rl.line_id WHERE rl.log_date BETWEEN '2024-01-01' AND '2024-12-31' GROUP BY tl.line_id, tl.line_code, tl.line_name, tl.mode ORDER BY revenue_2024 DESC LIMIT 20;",
        ),
        (
            "multi_join_agg",
            "Summarize total scheduled vs actual travel minutes per vehicle model for trips on express lines.",
            "Join scheduled_trips, transit_lines (is_express = 1), and vehicles grouped by vehicle_model.",
            "SELECT v.vehicle_model, COUNT(st.trip_id) AS express_trips, SUM(st.scheduled_mins) AS sum_scheduled_mins, SUM(st.actual_mins) AS sum_actual_mins FROM scheduled_trips st JOIN transit_lines tl ON st.line_id = tl.line_id JOIN vehicles v ON st.vehicle_id = v.vehicle_id WHERE tl.is_express = 1 GROUP BY v.vehicle_model ORDER BY express_trips DESC;",
        ),
        (
            "multi_join_agg",
            "Count scheduled trips arriving at University district stations by transit mode.",
            "Join scheduled_trips, transit_lines, and stations (on dest_station_id) where district = 'University'.",
            "SELECT tl.mode, COUNT(st.trip_id) AS arriving_trips, ROUND(AVG(st.delay_mins), 2) AS avg_delay FROM scheduled_trips st JOIN transit_lines tl ON st.line_id = tl.line_id JOIN stations d ON st.dest_station_id = d.station_id WHERE d.district = 'University' GROUP BY tl.mode ORDER BY arriving_trips DESC;",
        ),
        (
            "multi_join_agg",
            "Identify stations opened in 2000 or later that logged at least 3,000 total boardings.",
            "Join stations (opened_year >= 2000) and ridership_logs, group by station, and filter HAVING SUM(boardings) >= 3000.",
            "SELECT s.station_id, s.station_name, s.opened_year, SUM(rl.boardings) AS total_boardings FROM stations s JOIN ridership_logs rl ON s.station_id = rl.station_id WHERE s.opened_year >= 2000 GROUP BY s.station_id, s.station_name, s.opened_year HAVING SUM(rl.boardings) >= 3000 ORDER BY total_boardings DESC;",
        ),
        (
            "multi_join_agg",
            "Compare average boardings across vehicle status categories by matching lines.",
            "Join transit_lines, vehicles, and ridership_logs grouped by vehicle status.",
            "SELECT v.status AS vehicle_status, COUNT(DISTINCT v.vehicle_id) AS vehicles, ROUND(AVG(rl.boardings), 1) AS avg_line_boardings FROM vehicles v JOIN transit_lines tl ON v.line_id = tl.line_id JOIN ridership_logs rl ON tl.line_id = rl.line_id GROUP BY v.status ORDER BY vehicles DESC;",
        ),
        # --- cte_date_window (18) ---
        (
            "cte_date_window",
            "Compute monthly fare revenue and running cumulative fare revenue across the dataset.",
            "Aggregate ridership_logs by YYYY-MM in a CTE, then apply SUM(monthly_rev) OVER (ORDER BY log_month).",
            "WITH m_rev AS (SELECT strftime('%Y-%m', log_date) AS log_month, ROUND(SUM(fare_revenue), 2) AS monthly_rev FROM ridership_logs GROUP BY log_month) SELECT log_month, monthly_rev, ROUND(SUM(monthly_rev) OVER (ORDER BY log_month), 2) AS cumulative_rev FROM m_rev ORDER BY log_month;",
        ),
        (
            "cte_date_window",
            "Rank stations within each district by total boardings.",
            "Sum boardings per station and district in a CTE, then compute RANK() OVER (PARTITION BY district ORDER BY total_boardings DESC).",
            "WITH st_b AS (SELECT s.district, s.station_id, s.station_name, SUM(rl.boardings) AS total_boardings FROM stations s JOIN ridership_logs rl ON s.station_id = rl.station_id GROUP BY s.district, s.station_id, s.station_name) SELECT district, station_id, station_name, total_boardings, RANK() OVER (PARTITION BY district ORDER BY total_boardings DESC) AS district_rank FROM st_b ORDER BY district, district_rank LIMIT 150;",
        ),
        (
            "cte_date_window",
            "Show month-over-month average trip delay and change from the prior month.",
            "Group scheduled_trips by service_date YYYY-MM in a CTE and use LAG() OVER (ORDER BY svc_month).",
            "WITH m_delay AS (SELECT strftime('%Y-%m', service_date) AS svc_month, ROUND(AVG(delay_mins), 2) AS avg_delay FROM scheduled_trips GROUP BY svc_month) SELECT svc_month, avg_delay, LAG(avg_delay) OVER (ORDER BY svc_month) AS prev_month_delay, ROUND(avg_delay - LAG(avg_delay) OVER (ORDER BY svc_month), 2) AS mom_delay_diff FROM m_delay ORDER BY svc_month;",
        ),
        (
            "cte_date_window",
            "Compute a 3-month rolling average of monthly boardings.",
            "Aggregate ridership_logs by YYYY-MM in a CTE and compute AVG(boardings) OVER (ROWS BETWEEN 2 PRECEDING AND CURRENT ROW).",
            "WITH m_board AS (SELECT strftime('%Y-%m', log_date) AS log_month, SUM(boardings) AS total_boardings FROM ridership_logs GROUP BY log_month) SELECT log_month, total_boardings, ROUND(AVG(total_boardings) OVER (ORDER BY log_month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 1) AS rolling_3m_boardings FROM m_board ORDER BY log_month;",
        ),
        (
            "cte_date_window",
            "Find the top 2 transit lines by fare revenue within each transit mode.",
            "Aggregate fare_revenue by mode and line in a CTE and keep ROW_NUMBER() <= 2 per mode.",
            "WITH line_rev AS (SELECT tl.mode, tl.line_id, tl.line_code, tl.line_name, ROUND(SUM(rl.fare_revenue), 2) AS total_rev FROM transit_lines tl JOIN ridership_logs rl ON tl.line_id = rl.line_id GROUP BY tl.mode, tl.line_id, tl.line_code, tl.line_name), ranked AS (SELECT mode, line_id, line_code, line_name, total_rev, ROW_NUMBER() OVER (PARTITION BY mode ORDER BY total_rev DESC, line_id) AS rn FROM line_rev) SELECT mode, line_id, line_code, line_name, total_rev, rn FROM ranked WHERE rn <= 2 ORDER BY mode, rn;",
        ),
        (
            "cte_date_window",
            "Calculate quarterly trip counts and each quarter's share of total scheduled trips.",
            "Group scheduled_trips by year-quarter in a CTE and compute share via SUM() OVER ().",
            "WITH q_trips AS (SELECT strftime('%Y', service_date) || '-Q' || ((CAST(strftime('%m', service_date) AS INTEGER) + 2) / 3) AS qtr, COUNT(*) AS trip_count FROM scheduled_trips GROUP BY qtr) SELECT qtr, trip_count, ROUND(100.0 * trip_count / SUM(trip_count) OVER (), 2) AS share_pct FROM q_trips ORDER BY qtr;",
        ),
        (
            "cte_date_window",
            "Find the most recent scheduled trip recorded for each transit vehicle.",
            "Partition scheduled_trips by vehicle_id ordered by service_date DESC, trip_id DESC via ROW_NUMBER().",
            "WITH latest_trip AS (SELECT vehicle_id, trip_id, line_id, service_date, delay_mins, ROW_NUMBER() OVER (PARTITION BY vehicle_id ORDER BY service_date DESC, trip_id DESC) AS rn FROM scheduled_trips) SELECT vehicle_id, trip_id, line_id, service_date, delay_mins FROM latest_trip WHERE rn = 1 ORDER BY service_date DESC;",
        ),
        (
            "cte_date_window",
            "Compare each transit mode's average delay against the system-wide mean delay.",
            "Compute mean delay per mode in a CTE and overall mean using AVG() OVER ().",
            "WITH mode_d AS (SELECT tl.mode, ROUND(AVG(st.delay_mins), 2) AS mode_avg_delay FROM transit_lines tl JOIN scheduled_trips st ON tl.line_id = st.line_id GROUP BY tl.mode) SELECT mode, mode_avg_delay, ROUND(AVG(mode_avg_delay) OVER (), 2) AS system_avg, ROUND(mode_avg_delay - AVG(mode_avg_delay) OVER (), 2) AS diff_from_system FROM mode_d ORDER BY mode_avg_delay DESC;",
        ),
        (
            "cte_date_window",
            "Track delay difference between consecutive scheduled trips on subway lines.",
            "Join scheduled_trips with transit_lines (mode = 'subway') in a CTE and use LAG(delay_mins) OVER (PARTITION BY line_id ORDER BY service_date, trip_id).",
            "WITH sub_trips AS (SELECT st.line_id, st.trip_id, st.service_date, st.delay_mins, LAG(st.delay_mins) OVER (PARTITION BY st.line_id ORDER BY st.service_date, st.trip_id) AS prev_delay FROM scheduled_trips st JOIN transit_lines tl ON st.line_id = tl.line_id WHERE tl.mode = 'subway') SELECT line_id, trip_id, service_date, delay_mins, prev_delay, delay_mins - prev_delay AS delay_delta FROM sub_trips WHERE prev_delay IS NOT NULL ORDER BY line_id, service_date LIMIT 150;",
        ),
        (
            "cte_date_window",
            "Identify stations whose total boardings are in the top quartile (NTILE 4) of all stations.",
            "Sum boardings per station in a CTE, assign NTILE(4) OVER (ORDER BY total_boardings DESC), and select quartile 1.",
            "WITH st_tot AS (SELECT s.station_id, s.station_name, s.district, SUM(rl.boardings) AS total_boardings FROM stations s JOIN ridership_logs rl ON s.station_id = rl.station_id GROUP BY s.station_id, s.station_name, s.district), q AS (SELECT station_id, station_name, district, total_boardings, NTILE(4) OVER (ORDER BY total_boardings DESC) AS quartile FROM st_tot) SELECT station_id, station_name, district, total_boardings FROM q WHERE quartile = 1 ORDER BY total_boardings DESC;",
        ),
        (
            "cte_date_window",
            "Show monthly ridership share by time_bucket during 2025.",
            "Group 2025 ridership_logs by YYYY-MM and time_bucket in a CTE and divide by SUM() OVER (PARTITION BY log_month).",
            "WITH m_bkt AS (SELECT strftime('%Y-%m', log_date) AS log_month, time_bucket, SUM(boardings) AS boardings FROM ridership_logs WHERE log_date >= '2025-01-01' GROUP BY log_month, time_bucket) SELECT log_month, time_bucket, boardings, ROUND(100.0 * boardings / SUM(boardings) OVER (PARTITION BY log_month), 1) AS pct_of_month FROM m_bkt ORDER BY log_month, boardings DESC;",
        ),
        (
            "cte_date_window",
            "Find vehicles whose average trip delay exceeds the average delay of their vehicle_model.",
            "Aggregate delay per vehicle in a CTE, compute AVG(avg_delay) OVER (PARTITION BY vehicle_model), and filter above model average.",
            "WITH v_d AS (SELECT v.vehicle_id, v.fleet_number, v.vehicle_model, AVG(st.delay_mins) AS avg_delay FROM vehicles v JOIN scheduled_trips st ON v.vehicle_id = st.vehicle_id GROUP BY v.vehicle_id, v.fleet_number, v.vehicle_model), bench AS (SELECT vehicle_id, fleet_number, vehicle_model, ROUND(avg_delay, 2) AS avg_delay, ROUND(AVG(avg_delay) OVER (PARTITION BY vehicle_model), 2) AS model_avg FROM v_d) SELECT vehicle_id, fleet_number, vehicle_model, avg_delay, model_avg FROM bench WHERE avg_delay > model_avg ORDER BY (avg_delay - model_avg) DESC;",
        ),
        (
            "cte_date_window",
            "Compute running cumulative delayed trips (delay > 5 mins) by month per transit mode.",
            "Join scheduled_trips (delay_mins > 5) and transit_lines grouped by month and mode in a CTE, then compute cumulative SUM().",
            "WITH m_late AS (SELECT strftime('%Y-%m', st.service_date) AS svc_month, tl.mode, COUNT(*) AS late_trips FROM scheduled_trips st JOIN transit_lines tl ON st.line_id = tl.line_id WHERE st.delay_mins > 5 GROUP BY svc_month, tl.mode) SELECT svc_month, mode, late_trips, SUM(late_trips) OVER (PARTITION BY mode ORDER BY svc_month) AS cum_late_trips FROM m_late ORDER BY mode, svc_month;",
        ),
        (
            "cte_date_window",
            "Rank districts by percentage of trips experiencing zero delay.",
            "Join scheduled_trips and origin stations in a CTE, compute on-time pct per district, and rank with DENSE_RANK().",
            "WITH d_ot AS (SELECT s.district, ROUND(100.0 * AVG(CASE WHEN st.delay_mins = 0 THEN 1.0 ELSE 0.0 END), 2) AS on_time_pct FROM scheduled_trips st JOIN stations s ON st.origin_station_id = s.station_id GROUP BY s.district) SELECT district, on_time_pct, DENSE_RANK() OVER (ORDER BY on_time_pct DESC) AS punctuality_rank FROM d_ot ORDER BY punctuality_rank;",
        ),
        (
            "cte_date_window",
            "Compute day-of-week ridership boardings and rank weekdays from busiest to quietest.",
            "Extract strftime('%w', log_date) in a CTE, aggregate boardings, and rank.",
            "WITH dow_b AS (SELECT CAST(strftime('%w', log_date) AS INTEGER) AS weekday_num, SUM(boardings) AS total_boardings, ROUND(AVG(boardings), 1) AS avg_boardings FROM ridership_logs GROUP BY weekday_num) SELECT weekday_num, total_boardings, avg_boardings, RANK() OVER (ORDER BY total_boardings DESC) AS busy_rank FROM dow_b ORDER BY weekday_num;",
        ),
        (
            "cte_date_window",
            "Calculate each district's average station opening year and compare it against the system-wide average.",
            "Aggregate AVG(opened_year) per district in a CTE and compute system average via AVG() OVER ().",
            "WITH d_age AS (SELECT district, COUNT(*) AS station_count, ROUND(AVG(opened_year), 1) AS avg_opened_year FROM stations GROUP BY district) SELECT district, station_count, avg_opened_year, ROUND(AVG(avg_opened_year) OVER (), 1) AS system_avg_year, ROUND(avg_opened_year - AVG(avg_opened_year) OVER (), 1) AS diff_years FROM d_age ORDER BY avg_opened_year;",
        ),
        (
            "cte_date_window",
            "Find the worst single-day delay trip for each transit mode in 2024.",
            "Join scheduled_trips (2024) and transit_lines in a CTE, apply ROW_NUMBER() OVER (PARTITION BY mode ORDER BY delay_mins DESC, trip_id), and select rn = 1.",
            "WITH ranked_d AS (SELECT tl.mode, tl.line_code, st.trip_id, st.service_date, st.delay_mins, ROW_NUMBER() OVER (PARTITION BY tl.mode ORDER BY st.delay_mins DESC, st.trip_id) AS rn FROM scheduled_trips st JOIN transit_lines tl ON st.line_id = tl.line_id WHERE st.service_date BETWEEN '2024-01-01' AND '2024-12-31') SELECT mode, line_code, trip_id, service_date, delay_mins FROM ranked_d WHERE rn = 1 ORDER BY delay_mins DESC;",
        ),
        (
            "cte_date_window",
            "Compute monthly express vs local fare revenue and express share of monthly revenue.",
            "Join ridership_logs and transit_lines grouped by month and is_express in a CTE, then compute percentage share per month.",
            "WITH m_exp AS (SELECT strftime('%Y-%m', rl.log_date) AS log_month, tl.is_express, ROUND(SUM(rl.fare_revenue), 2) AS rev FROM ridership_logs rl JOIN transit_lines tl ON rl.line_id = tl.line_id GROUP BY log_month, tl.is_express) SELECT log_month, is_express, rev, ROUND(100.0 * rev / SUM(rev) OVER (PARTITION BY log_month), 1) AS month_share_pct FROM m_exp ORDER BY log_month, is_express;",
        ),
        # --- unanswerable_missing_col (7) ---
        (
            "unanswerable_missing_col",
            "How many mechanical breakdowns occurred on commuter rail trains in 2024?",
            "Unanswerable: scheduled_trips logs delay_mins and vehicles logs status ('in_service', 'maintenance', 'reserve'), with no mechanical breakdown reason or incident table.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "List the names of transit drivers or operators with the highest on-time rate.",
            "Unanswerable: there is no driver, operator, or crew table or column in the municipal_transit schema.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "What percentage of riders paid with a monthly pass versus contactless credit card?",
            "Unanswerable: ridership_logs tracks boardings and fare_revenue, without any fare_type or payment_method column.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "Calculate total electricity or diesel fuel consumed per vehicle model.",
            "Unanswerable: vehicles and scheduled_trips do not include fuel_liters, kwh_used, or energy consumption columns.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "Which trips were cancelled due to severe snowstorms?",
            "Unanswerable: scheduled_trips does not have a cancellation_flag, weather_condition, or trip status column.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "Show the GPS coordinates of the busiest Downtown stations.",
            "Unanswerable: the stations table contains station_code, station_name, district, accessible, and opened_year, with no latitude or longitude columns.",
            None,
        ),
        (
            "unanswerable_missing_col",
            "What is the total maintenance repair cost per transit line?",
            "Unanswerable: there are no repair cost, budget, or expense columns in vehicles or transit_lines.",
            None,
        ),
        # --- unanswerable_ambiguous (5) ---
        (
            "unanswerable_ambiguous",
            "Which transit lines are unreliable?",
            "Ambiguous: 'unreliable' has no defined metric or threshold (e.g., average delay_mins cutoff, share of trips delayed > X minutes, or vehicle maintenance ratio).",
            None,
        ),
        (
            "unanswerable_ambiguous",
            "Show overcrowded stations during rush hour.",
            "Ambiguous: 'overcrowded' lacks a boardings threshold, and 'rush hour' could mean morning_peak, evening_peak, or both combined.",
            None,
        ),
        (
            "unanswerable_ambiguous",
            "List aging vehicles that should be retired soon.",
            "Ambiguous: 'aging' does not specify a cutoff in_service_year, and 'should be retired' has no defined status or delay criteria.",
            None,
        ),
        (
            "unanswerable_ambiguous",
            "Find underserved neighborhoods in the city.",
            "Ambiguous: 'underserved' is undefined in the schema (low station count per district, low accessible ratio, few express lines, or low trip count).",
            None,
        ),
        (
            "unanswerable_ambiguous",
            "Which routes have bad service quality?",
            "Ambiguous: 'bad service quality' has no explicit threshold across delay_mins, vehicle maintenance status, accessibility, or ridership metrics.",
            None,
        ),
    ],
}


def _run_readonly_query(db_path: Path, sql: str) -> list[tuple[Any, ...]]:
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        conn.set_progress_handler(lambda: 1, 50_000)
        return conn.execute(sql).fetchall()
    finally:
        conn.set_progress_handler(None, 0)
        conn.close()


def build_holdout_eval(project_root: Path | None = None) -> list[dict[str, Any]]:
    """Build and verify schemas/holdout_eval.jsonl and return all 300 cases."""
    root = project_root or Path(__file__).resolve().parent.parent
    manifest_path = root / "schemas" / "schema_manifest.json"
    manifest: dict[str, dict[str, str]] = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    test_dbs = sorted(db_id for db_id, meta in manifest.items() if meta["split"] == "test")
    if set(test_dbs) != set(HOLDOUT_CASES):
        raise AssertionError(
            f"Mismatch between manifest test_dbs {test_dbs} and HOLDOUT_CASES {sorted(HOLDOUT_CASES)}"
        )

    records: list[dict[str, Any]] = []
    seen_questions: set[tuple[str, str]] = set()
    answerable_count = 0
    unanswerable_count = 0

    for db_id in test_dbs:
        meta = manifest[db_id]
        db_path = root / meta["db_path"]
        ddl = meta["ddl"]
        cases = HOLDOUT_CASES[db_id]

        stratum_counts = Counter(c[0] for c in cases)
        if dict(stratum_counts) != EXPECTED_STRATA_COUNTS:
            raise AssertionError(
                f"{db_id}: expected strata {EXPECTED_STRATA_COUNTS}, got {dict(stratum_counts)}"
            )

        per_stratum_idx: Counter[str] = Counter()
        for stratum, question, reasoning, sql in cases:
            per_stratum_idx[stratum] += 1
            norm_key = (db_id, " ".join(question.strip().lower().split()))
            if norm_key in seen_questions:
                raise AssertionError(f"Duplicate question in holdout_eval: {norm_key}")
            seen_questions.add(norm_key)

            is_unanswerable = stratum.startswith("unanswerable_")
            answerable = not is_unanswerable
            if is_unanswerable:
                if sql is not None:
                    raise AssertionError(f"{db_id}/{stratum}: unanswerable case must have sql=None")
                if len(reasoning.strip()) < 20:
                    raise AssertionError(f"{db_id}/{stratum}: unanswerable reasoning too short")
                unanswerable_count += 1
            else:
                if not sql or not sql.strip():
                    raise AssertionError(f"{db_id}/{stratum}: answerable case missing SQL")
                rows = _run_readonly_query(db_path, sql)
                if not (1 <= len(rows) <= 2000):
                    raise AssertionError(
                        f"{db_id}/{stratum} ({question[:50]}): returned {len(rows)} rows, expected 1-2000"
                    )
                answerable_count += 1

            records.append(
                {
                    "id": f"{db_id}__{stratum}__{per_stratum_idx[stratum]:02d}",
                    "db_id": db_id,
                    "stratum": stratum,
                    "ddl": ddl,
                    "question": question,
                    "answerable": answerable,
                    "reasoning": reasoning,
                    "sql": sql,
                }
            )

    if len(records) != 300 or answerable_count != 240 or unanswerable_count != 60:
        raise AssertionError(
            f"Unexpected totals: total={len(records)}, answerable={answerable_count}, unanswerable={unanswerable_count}"
        )

    out_path = root / "schemas" / "holdout_eval.jsonl"
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return records


def main() -> None:
    records = build_holdout_eval()
    print(f"Generated and verified {len(records)} holdout benchmark cases -> schemas/holdout_eval.jsonl")


if __name__ == "__main__":
    main()
