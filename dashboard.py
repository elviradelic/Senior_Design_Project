import os
import re
import time
import streamlit as st
import pandas as pd
import psycopg2

st.set_page_config(
    page_title="Smart Traffic Monitoring Dashboard",
    layout="wide"
)

st.title("Smart Traffic Monitoring Dashboard")
st.write(
    "Dashboard for detected license plates, access status, OCR images, "
    "admin management, campus visits, and security alerts."
)


# ================= DATABASE =================

def get_connection():
    return psycopg2.connect(
        dbname="traffic_db",
        user="postgres",
        password="elkica12345",
        host="localhost",
        port="5432"
    )


# ================= HELPERS =================

def clean_plate(text: str) -> str:
    if text is None:
        return ""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def create_match_key(text: str) -> str:
    text = clean_plate(text)

    mapping = {
        "O": "0",
        "Q": "0",
        "D": "0",
        "I": "1",
        "L": "1",
        "T": "1",
        "Z": "7",
        "S": "5",
        "B": "8",
        "G": "4",
        "9": "2",
    }

    return "".join(mapping.get(char, char) for char in text)


def safe_dataframe(dataframe, height=None):
    dataframe = dataframe.reset_index(drop=True)

    if height is None:
        st.dataframe(
            dataframe,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.dataframe(
            dataframe,
            use_container_width=True,
            hide_index=True,
            height=height
        )

# ================= LOAD DATA =================

def load_detections():
    conn = get_connection()
    query = """
        SELECT 
            d.id,
            d.raw_plate_text,
            d.normalized_plate_text,
            d.match_key,
            d.matched_plate_text,
            d.vehicle_type,
            d.country,
            d.country_code,
            d.country_confidence,
            d.confidence,
            d.access_status,
            d.access_decision,
            d.camera_role,
            d.source,
            d.plate_image_path,
            d.detected_at,
            g.group_name
        FROM detections d
        LEFT JOIN authorized_vehicles a
            ON d.matched_plate_text = a.plate_text
        LEFT JOIN vehicle_groups g
            ON a.group_id = g.id
        ORDER BY d.detected_at DESC;
    """
    df = pd.read_sql(query, conn)
    conn.close()
    return df


def load_authorized_vehicles():
    conn = get_connection()
    query = """
        SELECT
            a.id,
            a.plate_text,
            a.normalized_plate_text,
            a.match_key,
            a.owner_name,
            g.group_name,
            a.country,
            a.country_code,
            a.is_active,
            a.created_at
        FROM authorized_vehicles a
        LEFT JOIN vehicle_groups g
            ON a.group_id = g.id
        ORDER BY a.created_at DESC;
    """
    df = pd.read_sql(query, conn)
    conn.close()
    return df


def load_vehicle_groups():
    conn = get_connection()
    query = """
        SELECT id, group_name
        FROM vehicle_groups
        ORDER BY group_name;
    """
    df = pd.read_sql(query, conn)
    conn.close()
    return df


def load_campus_visits():
    conn = get_connection()
    query = """
        SELECT
            id,
            normalized_plate_text,
            entry_time,
            exit_time,
            ROUND(duration_minutes::numeric, 2) AS duration_minutes,
            entry_detection_id,
            exit_detection_id,
            status
        FROM campus_visits
        ORDER BY id DESC;
    """
    df = pd.read_sql(query, conn)
    conn.close()
    return df


def load_blacklisted_vehicles():
    conn = get_connection()
    query = """
        SELECT
            id,
            plate_text,
            normalized_plate_text,
            match_key,
            reason,
            created_at
        FROM blacklisted_vehicles
        ORDER BY created_at DESC;
    """
    df = pd.read_sql(query, conn)
    conn.close()
    return df


# ================= INSERT DATA =================

def add_authorized_vehicle(plate_text, owner_name, group_id, country):
    conn = get_connection()
    cursor = conn.cursor()

    normalized_text = clean_plate(plate_text)
    match_key = create_match_key(normalized_text)

    cursor.execute(
        """
        INSERT INTO authorized_vehicles (
            plate_text,
            normalized_plate_text,
            match_key,
            owner_name,
            group_id,
            country,
            is_active
        )
        VALUES (%s, %s, %s, %s, %s, %s, TRUE)
        """,
        (
            normalized_text,
            normalized_text,
            match_key,
            owner_name,
            group_id,
            country
        )
    )

    conn.commit()
    cursor.close()
    conn.close()


def add_blacklisted_vehicle(plate_text, reason):
    conn = get_connection()
    cursor = conn.cursor()

    normalized_text = clean_plate(plate_text)
    match_key = create_match_key(normalized_text)

    cursor.execute(
        """
        INSERT INTO blacklisted_vehicles (
            plate_text,
            normalized_plate_text,
            match_key,
            reason
        )
        VALUES (%s, %s, %s, %s)
        """,
        (
            normalized_text,
            normalized_text,
            match_key,
            reason
        )
    )

    conn.commit()
    cursor.close()
    conn.close()


# ================= IMAGE TABLE =================

def show_detections_with_images(dataframe):
    if dataframe.empty:
        st.info("No detections found.")
        return

    header = st.columns([1.2, 1.4, 1.4, 1.4, 1.6, 1.2, 1.3, 1.4, 2])

    header[0].markdown("**Image**")
    header[1].markdown("**Raw Plate**")
    header[2].markdown("**Normalized**")
    header[3].markdown("**Matched**")
    header[4].markdown("**Status**")
    header[5].markdown("**Camera**")
    header[6].markdown("**Group**")
    header[7].markdown("**Country**")
    header[8].markdown("**Detected At**")

    st.divider()

    for _, row in dataframe.reset_index(drop=True).iterrows():
        cols = st.columns([1.2, 1.4, 1.4, 1.4, 1.6, 1.2, 1.3, 1.4, 2])

        image_path = row.get("plate_image_path", "")

        if image_path and os.path.exists(image_path):
            cols[0].image(image_path, width=95)
        else:
            cols[0].write("No image")

        cols[1].write(row.get("raw_plate_text", ""))
        cols[2].write(row.get("normalized_plate_text", ""))
        cols[3].write(row.get("matched_plate_text", ""))
        cols[4].write(row.get("access_status", ""))
        cols[5].write(row.get("camera_role", ""))
        cols[6].write(row.get("group_name", "") or "N/A")
        cols[7].write(row.get("country", ""))
        cols[8].write(str(row.get("detected_at", "")))

        st.divider()


# ================= MAIN DATA =================

df = load_detections()


# ================= SIDEBAR =================

st.sidebar.header("Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "Dashboard",
        "OCR Images",
        "Admin Panel",
        "Authorized Vehicles",
        "Campus Visits",
        "Blacklisted Vehicles"
    ]
)

st.sidebar.header("Dashboard Controls")

auto_refresh = st.sidebar.checkbox("Enable auto refresh", value=True)
refresh_interval = st.sidebar.slider(
    "Refresh interval (seconds)",
    min_value=1,
    max_value=30,
    value=1
)

if st.sidebar.button("Refresh now"):
    st.rerun()


# ================= FILTERS =================

st.sidebar.header("Filters")

search_plate = st.sidebar.text_input("Search plate")

if not df.empty:
    vehicle_types = sorted(df["vehicle_type"].dropna().unique())
    statuses = sorted(df["access_status"].dropna().unique())
    camera_roles = sorted(df["camera_role"].dropna().unique())
else:
    vehicle_types = []
    statuses = []
    camera_roles = []

selected_types = st.sidebar.multiselect(
    "Select vehicle types",
    vehicle_types,
    default=vehicle_types
)

selected_statuses = st.sidebar.multiselect(
    "Select access status",
    statuses,
    default=statuses
)

selected_camera_roles = st.sidebar.multiselect(
    "Select camera role",
    camera_roles,
    default=camera_roles
)

filtered_df = df.copy()

if not filtered_df.empty:
    for col in [
        "raw_plate_text",
        "normalized_plate_text",
        "matched_plate_text",
        "vehicle_type",
        "access_status",
        "camera_role",
        "plate_image_path",
        "group_name",
        "country"
    ]:
        if col in filtered_df.columns:
            filtered_df[col] = filtered_df[col].fillna("")

    if search_plate:
        search_value = search_plate.upper()
        filtered_df = filtered_df[
            filtered_df["raw_plate_text"].str.upper().str.contains(search_value, na=False)
            | filtered_df["normalized_plate_text"].str.upper().str.contains(search_value, na=False)
            | filtered_df["matched_plate_text"].str.upper().str.contains(search_value, na=False)
        ]

    if selected_types:
        filtered_df = filtered_df[filtered_df["vehicle_type"].isin(selected_types)]

    if selected_statuses:
        filtered_df = filtered_df[filtered_df["access_status"].isin(selected_statuses)]

    if selected_camera_roles:
        filtered_df = filtered_df[filtered_df["camera_role"].isin(selected_camera_roles)]


# ================= DASHBOARD PAGE =================

if page == "Dashboard":

    st.subheader("Detected License Plates")

    if df.empty:
        st.warning("No data found in the database.")
    else:
        col1, col2, col3, col4, col5, col6, col7, col8 = st.columns(8)

        with col1:
            st.metric("Total Detections", len(df))

        with col2:
            st.metric("Filtered Results", len(filtered_df))

        with col3:
            st.metric("Unique Plates", filtered_df["normalized_plate_text"].nunique())

        with col4:
            authorized_count = (filtered_df["access_status"] == "AUTHORIZED").sum()
            st.metric("Authorized", authorized_count)

        with col5:
            partial_count = (filtered_df["access_status"] == "PARTIAL_AUTHORIZED").sum()
            st.metric("Partial Authorized", partial_count)

        with col6:
            unauthorized_count = (filtered_df["access_status"] == "UNAUTHORIZED").sum()
            st.metric("Unauthorized", unauthorized_count)

        with col7:
            blacklisted_count = (filtered_df["access_status"] == "BLACKLISTED").sum()
            st.metric("Blacklisted", blacklisted_count)

        with col8:
            st.metric("Vehicle Groups", filtered_df["group_name"].nunique())

        latest_detection = filtered_df.head(1)

        if not latest_detection.empty:
            latest = latest_detection.iloc[0]

            st.subheader("Latest Ramp Decision")

            status = latest["access_status"]

            if status == "AUTHORIZED":
                st.success(f"RAMP OPEN — {latest['normalized_plate_text']}")
            elif status == "PARTIAL_AUTHORIZED":
                st.warning(f"RAMP OPEN WITH WARNING — {latest['normalized_plate_text']}")
            elif status == "BLACKLISTED":
                st.error(f"SECURITY ALERT / ACCESS BLOCKED — {latest['normalized_plate_text']}")
            elif status == "MANUAL_ALLOWED":
                st.info(f"MANUALLY ALLOWED — {latest['normalized_plate_text']}")
            else:
                st.error(f"RAMP CLOSED / MANUAL REVIEW — {latest['normalized_plate_text']}")

            if latest.get("plate_image_path") and os.path.exists(latest["plate_image_path"]):
                st.image(latest["plate_image_path"], caption="Latest OCR plate image", width=240)

        security_alerts = filtered_df[filtered_df["access_status"] == "BLACKLISTED"]

        if not security_alerts.empty:
            st.subheader("Recent Security Alerts")
            st.error("Blacklisted vehicle detected!")
            show_detections_with_images(security_alerts.head(10))

        st.subheader("Detection Records")
        show_detections_with_images(filtered_df.head(30))

        st.subheader("Access Status Overview")
        st.bar_chart(filtered_df["access_status"].value_counts())

        st.subheader("Camera Role Overview")
        st.bar_chart(filtered_df["camera_role"].value_counts())

        st.subheader("Detections by Group")
        if "group_name" in filtered_df.columns:
            st.bar_chart(filtered_df["group_name"].replace("", "N/A").value_counts())

        st.subheader("Detections Over Time")
        time_df = filtered_df.copy()
        time_df["detected_at"] = pd.to_datetime(time_df["detected_at"])
        time_df["hour"] = time_df["detected_at"].dt.hour
        detections_by_hour = time_df.groupby("hour").size()
        st.line_chart(detections_by_hour)

        st.subheader("Most Frequent Plates")
        st.bar_chart(filtered_df["normalized_plate_text"].value_counts().head(10))


# ================= OCR IMAGES PAGE =================

elif page == "OCR Images":

    st.subheader("OCR Plate Image Preview")

    image_df = filtered_df[
        filtered_df["plate_image_path"].notna()
        & (filtered_df["plate_image_path"] != "")
    ].head(24)

    if image_df.empty:
        st.info("No OCR plate images available yet.")
    else:
        cols = st.columns(4)

        for index, row in image_df.reset_index(drop=True).iterrows():
            image_path = row["plate_image_path"]

            with cols[index % 4]:
                st.markdown(f"**Plate:** {row['raw_plate_text']}")
                st.markdown(f"**Status:** {row['access_status']}")
                st.markdown(f"**Camera:** {row['camera_role']}")
                st.markdown(f"**Group:** {row.get('group_name', 'N/A') or 'N/A'}")

                if os.path.exists(image_path):
                    st.image(
                        image_path,
                        caption=image_path,
                        use_container_width=True
                    )
                else:
                    st.warning(f"Image not found: {image_path}")


# ================= ADMIN PANEL PAGE =================

elif page == "Admin Panel":

    st.subheader("Admin Panel")

    groups_df = load_vehicle_groups()

    if groups_df.empty:
        st.warning("No vehicle groups found. Add groups in database first.")
        group_options = {}
    else:
        group_options = dict(zip(groups_df["group_name"], groups_df["id"]))

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Add Authorized from Detections",
            "Manual Authorized Entry",
            "Add Blacklisted Vehicle",
            "Manual Override"
        ]
    )

    unauthorized_df = filtered_df[filtered_df["access_status"] == "UNAUTHORIZED"]

    with tab1:
        st.write("Add a detected unauthorized plate directly to authorized vehicles.")

        if not unauthorized_df.empty and group_options:
            selected_plate = st.selectbox(
                "Select detected plate",
                unauthorized_df["normalized_plate_text"].dropna().unique()
            )

            owner_name = st.text_input("Owner Name", key="owner_detected")

            selected_group = st.selectbox(
                "Select Group",
                list(group_options.keys()),
                key="group_detected"
            )

            country = st.text_input(
                "Country",
                value="Bosnia and Herzegovina",
                key="country_detected"
            )

            if st.button("Add Selected Plate To Authorized Vehicles"):
                try:
                    add_authorized_vehicle(
                        selected_plate,
                        owner_name,
                        group_options[selected_group],
                        country
                    )

                    st.success(f"Vehicle {selected_plate} added successfully!")
                    st.rerun()

                except Exception as e:
                    st.error(f"Database error: {e}")
        else:
            st.info("No unauthorized vehicles detected or no groups available.")

    with tab2:
        st.write("Manually add a vehicle that should be allowed to enter.")

        manual_plate = st.text_input("Plate Text", key="manual_plate")
        manual_owner = st.text_input("Owner Name", key="manual_owner")

        if group_options:
            manual_group = st.selectbox(
                "Select Group",
                list(group_options.keys()),
                key="manual_group"
            )
        else:
            manual_group = None

        manual_country = st.text_input(
            "Country",
            value="Bosnia and Herzegovina",
            key="manual_country"
        )

        if st.button("Add Manual Plate To Authorized Vehicles"):
            if manual_plate.strip() == "":
                st.error("Plate text cannot be empty.")
            elif not group_options:
                st.error("No groups available.")
            else:
                try:
                    add_authorized_vehicle(
                        manual_plate,
                        manual_owner,
                        group_options[manual_group],
                        manual_country
                    )

                    st.success(f"Vehicle {manual_plate} added successfully!")
                    st.rerun()

                except Exception as e:
                    st.error(f"Database error: {e}")

    with tab3:
        st.write("Add a vehicle to the blacklist. Blacklisted vehicles are blocked automatically.")

        blacklisted_plate = st.text_input("Blacklisted Plate Text", key="blacklisted_plate")
        blacklist_reason = st.text_area("Reason", key="blacklist_reason")

        if st.button("Add Vehicle To Blacklist"):
            if blacklisted_plate.strip() == "":
                st.error("Plate text cannot be empty.")
            else:
                try:
                    add_blacklisted_vehicle(
                        blacklisted_plate,
                        blacklist_reason
                    )

                    st.success(f"Vehicle {blacklisted_plate} added to blacklist!")
                    st.rerun()

                except Exception as e:
                    st.error(f"Database error: {e}")

    with tab4:
        st.write(
            "Manually allow an unauthorized detection without "
            "adding the vehicle permanently to authorized vehicles."
        )

        override_df = filtered_df[filtered_df["access_status"] == "UNAUTHORIZED"]

        if override_df.empty:
            st.info("No unauthorized detections available.")
        else:
            override_options = []

            for _, row in override_df.iterrows():
                label = (
                    f"{row['id']} | "
                    f"{row['normalized_plate_text']} | "
                    f"{row['camera_role']} | "
                    f"{row['detected_at']}"
                )

                override_options.append(label)

            selected_override = st.selectbox(
                "Select Detection",
                override_options
            )

            override_note = st.text_area(
                "Override Note",
                placeholder="Reason for manual access..."
            )

            if st.button("Allow Manually"):

                detection_id = int(selected_override.split("|")[0].strip())

                try:
                    conn = get_connection()
                    cursor = conn.cursor()

                    cursor.execute(
                        """
                        UPDATE detections
                        SET
                            manual_override = TRUE,
                            override_note = %s,
                            overridden_at = CURRENT_TIMESTAMP,
                            access_status = 'MANUAL_ALLOWED',
                            access_decision = 'MANUAL_OVERRIDE_ALLOW'
                        WHERE id = %s
                        """,
                        (override_note, detection_id)
                    )

                    conn.commit()
                    cursor.close()
                    conn.close()

                    st.success(f"Detection {detection_id} manually allowed!")
                    st.rerun()

                except Exception as e:
                    st.error(f"Database error: {e}")


# ================= AUTHORIZED VEHICLES PAGE =================

elif page == "Authorized Vehicles":

    st.subheader("Authorized Vehicles Database")

    authorized_df = load_authorized_vehicles()

    if authorized_df.empty:
        st.info("No authorized vehicles found.")
    else:
        active_df = authorized_df[authorized_df["is_active"] == True]
        inactive_df = authorized_df[authorized_df["is_active"] == False]

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Authorized", len(authorized_df))

        with col2:
            st.metric("Active Vehicles", len(active_df))

        with col3:
            st.metric("Inactive Vehicles", len(inactive_df))

        st.subheader("Authorized Vehicles by Group")
        st.bar_chart(authorized_df["group_name"].fillna("N/A").value_counts())

        st.subheader("All Authorized Vehicles")
        safe_dataframe(authorized_df)

        st.subheader("Deactivate / Reactivate Vehicle")

        vehicle_options = []

        for _, row in authorized_df.iterrows():
            status = "ACTIVE" if row["is_active"] else "INACTIVE"

            label = (
                f"{row['id']} | "
                f"{row['normalized_plate_text']} | "
                f"{status}"
            )

            vehicle_options.append(label)

        selected_vehicle = st.selectbox(
            "Select Vehicle",
            vehicle_options
        )

        selected_vehicle_id = int(selected_vehicle.split("|")[0].strip())
        selected_status = "ACTIVE" in selected_vehicle

        col1, col2 = st.columns(2)

        with col1:
            if selected_status:
                if st.button("Deactivate Vehicle"):
                    try:
                        conn = get_connection()
                        cursor = conn.cursor()

                        cursor.execute(
                            """
                            UPDATE authorized_vehicles
                            SET is_active = FALSE
                            WHERE id = %s
                            """,
                            (selected_vehicle_id,)
                        )

                        conn.commit()
                        cursor.close()
                        conn.close()

                        st.success("Vehicle deactivated successfully!")
                        st.rerun()

                    except Exception as e:
                        st.error(f"Database error: {e}")

        with col2:
            if not selected_status:
                if st.button("Reactivate Vehicle"):
                    try:
                        conn = get_connection()
                        cursor = conn.cursor()

                        cursor.execute(
                            """
                            UPDATE authorized_vehicles
                            SET is_active = TRUE
                            WHERE id = %s
                            """,
                            (selected_vehicle_id,)
                        )

                        conn.commit()
                        cursor.close()
                        conn.close()

                        st.success("Vehicle reactivated successfully!")
                        st.rerun()

                    except Exception as e:
                        st.error(f"Database error: {e}")


# ================= CAMPUS VISITS PAGE =================

elif page == "Campus Visits":

    st.subheader("Campus Visits Monitoring")

    visits_df = load_campus_visits()

    if visits_df.empty:
        st.info("No campus visits recorded.")
    else:
        on_campus_df = visits_df[visits_df["status"] == "ON_CAMPUS"]
        completed_df = visits_df[visits_df["status"] == "COMPLETED"]

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Visits", len(visits_df))

        with col2:
            st.metric("Currently On Campus", len(on_campus_df))

        with col3:
            st.metric("Completed Visits", len(completed_df))

        with col4:
            if not completed_df.empty:
                avg_duration = completed_df["duration_minutes"].mean()
                st.metric("Avg Duration (min)", round(avg_duration, 2))
            else:
                st.metric("Avg Duration (min)", 0)

        st.subheader("Vehicles Currently On Campus")

        if on_campus_df.empty:
            st.info("No vehicles currently on campus.")
        else:
            safe_dataframe(on_campus_df)

        st.subheader("All Campus Visits")
        safe_dataframe(visits_df)

        if not completed_df.empty:
            st.subheader("Completed Visit Durations")
            duration_chart = completed_df.set_index("normalized_plate_text")["duration_minutes"]
            st.bar_chart(duration_chart)

            st.subheader("Most Frequent Campus Vehicles")
            top_visits = completed_df["normalized_plate_text"].value_counts().head(10)
            st.bar_chart(top_visits)


# ================= BLACKLIST PAGE =================

elif page == "Blacklisted Vehicles":

    st.subheader("Blacklisted Vehicles")

    blacklist_df = load_blacklisted_vehicles()

    if blacklist_df.empty:
        st.info("No blacklisted vehicles found.")
    else:
        st.error("SECURITY ALERT SYSTEM ACTIVE")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Blacklisted Vehicles", len(blacklist_df))

        with col2:
            detected_blacklisted_count = (
                filtered_df["access_status"] == "BLACKLISTED"
            ).sum()

            st.metric("Detected Blacklist Alerts", detected_blacklisted_count)

        safe_dataframe(blacklist_df)

        alerts_df = filtered_df[filtered_df["access_status"] == "BLACKLISTED"]

        if not alerts_df.empty:
            st.subheader("Recent Security Alerts")
            show_detections_with_images(alerts_df.head(10))


# ================= AUTO REFRESH =================
# Auto-refresh je ograničen samo na glavne monitoring stranice da ne remeti admin forme.

if auto_refresh and page in ["Dashboard", "OCR Images", "Campus Visits"]:
    time.sleep(refresh_interval)
    st.rerun()
