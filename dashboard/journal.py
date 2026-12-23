"""Session-only caregiver journal for manually entered or imported daily totals."""
from datetime import date, timedelta

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

COLUMNS = ["person_id", "date", "walking_min"]
REVIEW_OPTIONS = ["Not reviewed", "Reviewed", "Check-in planned"]


def validate_entries(frame, today):
    missing = set(COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError("CSV needs person_id, date and walking_min columns.")
    result = frame[COLUMNS].copy()
    result["person_id"] = result.person_id.astype("string").str.strip()
    if result.person_id.isna().any() or result.person_id.eq("").any():
        raise ValueError("Each entry needs a nonempty anonymous person ID.")
    dates = pd.to_datetime(result.date, format="%Y-%m-%d", errors="coerce")
    if dates.isna().any() or (dates.dt.date > today).any():
        raise ValueError("Use valid YYYY-MM-DD dates up to today.")
    result["date"] = dates.dt.strftime("%Y-%m-%d")
    minutes = pd.to_numeric(result.walking_min, errors="coerce")
    if not np.isfinite(minutes).all() or not minutes.between(0, 1440).all():
        raise ValueError("Walking minutes must be a number between 0 and 1440.")
    result["walking_min"] = minutes.astype(float)
    if result.duplicated(["person_id", "date"]).any():
        raise ValueError("Each person and date must appear only once in an import.")
    if result.empty:
        raise ValueError("The file has no entries.")
    return result


def save_entries(new, replace):
    existing = st.session_state.journal_entries
    combined = pd.concat([existing, new], ignore_index=True)
    if combined.duplicated(["person_id", "date"]).any() and not replace:
        raise ValueError("An entry already exists for that person and date. Enable replacement to update it.")
    st.session_state.journal_entries = combined.drop_duplicates(["person_id", "date"], keep="last")


def render_journal():
    today = date.today()
    if "journal_entries" not in st.session_state:
        st.session_state.journal_entries = pd.DataFrame(columns=COLUMNS)
    if "journal_reviews" not in st.session_state:
        st.session_state.journal_reviews = {}

    st.markdown('<div class="section">Caregiver workspace</div>', unsafe_allow_html=True)
    st.title("Daily activity journal")
    st.caption("Enter completed daily walking totals or import a CSV to compare a day with its recent history.")
    st.info("Journal entries stay in this browser session. Use anonymous IDs and export before closing. "
            "This prototype has no account protection or permanent storage.")

    with st.expander("Add a daily entry", expanded=st.session_state.journal_entries.empty):
        with st.form("journal_entry"):
            person = st.text_input("Anonymous person ID", placeholder="e.g. P-001")
            entry_date = st.date_input("Date", value=today, max_value=today)
            minutes = st.number_input("Walking minutes for the day", 0.0, 1440.0, 0.0, step=0.5)
            complete = st.checkbox("This is the complete total for the day")
            replace = st.checkbox("Replace an existing entry for this person and date")
            submitted = st.form_submit_button("Save daily entry", type="primary")
        if submitted:
            try:
                if not complete:
                    raise ValueError("Confirm that this is a complete daily total before saving.")
                entry = validate_entries(pd.DataFrame([{"person_id": person, "date": str(entry_date),
                                                        "walking_min": minutes}]), today)
                save_entries(entry, replace)
                st.success("Daily entry saved for this session.")
            except ValueError as exc:
                st.error(str(exc))

    with st.expander("Import daily totals from CSV"):
        st.caption("Use complete daily totals. Required columns are person_id, date (YYYY-MM-DD), "
                   "and walking_min. An exported review column can also be restored.")
        template = "person_id,date,walking_min\nP-001," + str(today - timedelta(days=1)) + ",20\n"
        st.download_button("Download example CSV", template, "journal-example.csv", "text/csv")
        with st.form("journal_import"):
            upload = st.file_uploader("Choose a CSV", type=["csv"])
            replace_import = st.checkbox("Replace matching person and date entries")
            import_now = st.form_submit_button("Import entries")
        if import_now:
            if upload is None:
                st.error("Choose a CSV first.")
            else:
                try:
                    frame = pd.read_csv(upload, dtype={"person_id": "string"})
                    entries = validate_entries(frame, today)
                    reviews = frame["review"].fillna("Not reviewed").astype(str) if "review" in frame else None
                    if reviews is not None and not reviews.isin(REVIEW_OPTIONS).all():
                        raise ValueError("Review values must be Not reviewed, Reviewed, or Check-in planned.")
                    save_entries(entries, replace_import)
                    if reviews is not None:
                        for pid, day_value, status in zip(entries.person_id, entries.date, reviews):
                            st.session_state.journal_reviews[(pid, day_value)] = status
                    st.success(f"Imported {len(entries)} entries.")
                except (ValueError, pd.errors.ParserError, UnicodeError) as exc:
                    st.error(f"Could not import CSV. {exc}")

    entries = st.session_state.journal_entries
    if entries.empty:
        st.caption("Add at least three prior daily totals to calculate a baseline for a later day.")
        return

    person = st.selectbox("Journal person", sorted(entries.person_id.unique().tolist()))
    person_rows = entries[entries.person_id == person].sort_values("date")
    day = st.selectbox("Day to review", person_rows.date.tolist()[::-1])
    selected_day = date.fromisoformat(day)
    history = person_rows[(person_rows.date >= str(selected_day - timedelta(days=7))) &
                          (person_rows.date < day)]
    current = float(person_rows.loc[person_rows.date == day, "walking_min"].iloc[0])
    a, b, c = st.columns(3)
    a.metric("Selected day", f"{current:.1f} min")
    b.metric("Prior days logged", f"{len(history)} / 7")
    if len(history) >= 3:
        baseline = float(history.walking_min.mean())
        c.metric("Recent average", f"{baseline:.1f} min")
        if baseline == 0:
            st.info("The recent average is zero, so a percentage change cannot be calculated.")
        else:
            change = (baseline - current) / baseline * 100
            if change >= 40:
                st.warning(f"Walking is {change:.0f}% below the recent average. Consider a caregiver check-in.")
            else:
                st.info(f"Walking is {abs(change):.0f}% {'below' if change >= 0 else 'above'} the recent average.")
    else:
        c.metric("Recent average", "Unavailable")
        st.info("At least three prior days within the previous seven calendar days are needed.")
    st.caption("The 40% threshold is a demonstration rule. It has not been clinically validated. "
               "Missing days are excluded from the average.")

    chart_data = person_rows.copy()
    chart_data["date"] = pd.to_datetime(chart_data.date)
    chart = alt.Chart(chart_data).mark_line(point=True, color="#55c2b5").encode(
        x=alt.X("date:T", title="Logged date"),
        y=alt.Y("walking_min:Q", title="Walking minutes", scale=alt.Scale(zero=True)),
        tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d"), "walking_min:Q"]
    ).properties(height=245)
    st.altair_chart(chart, width="stretch")

    review_key = (person, day)
    options = REVIEW_OPTIONS
    previous = st.session_state.journal_reviews.get(review_key, options[0])
    review = st.selectbox("Caregiver review", options, index=options.index(previous),
                          key=f"journal_review_{person}_{day}")
    if st.button("Save review"):
        st.session_state.journal_reviews[review_key] = review
        st.success("Review saved for this session.")
    export = entries.copy()
    export["review"] = [st.session_state.journal_reviews.get((p, d), "Not reviewed")
                        for p, d in zip(export.person_id, export.date)]
    st.download_button("Export journal and reviews", export.to_csv(index=False),
                       "seniorcare-journal.csv", "text/csv")
    with st.expander("View journal entries"):
        st.dataframe(export, hide_index=True)

    with st.expander("Remove an entry"):
        st.caption(f"Remove the entry and review for {person} on {day} from this session.")
        confirm_remove = st.checkbox("Confirm removal", key=f"remove_{person}_{day}")
        if st.button("Remove selected entry", disabled=not confirm_remove):
            st.session_state.journal_entries = entries[
                ~((entries.person_id == person) & (entries.date == day))].reset_index(drop=True)
            st.session_state.journal_reviews.pop(review_key, None)
            st.rerun()
