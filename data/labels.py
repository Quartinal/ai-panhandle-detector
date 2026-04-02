# data/labels.py
"""
Ground-truth panhandle labels for all regions we can auto-render.
1 = has panhandle, 0 = no panhandle
Sources: US states via geopandas naturalearth, world countries via naturalearth_lowres
"""

# US States (NAME field in naturalearth)
US_STATE_LABELS = {
    # --- POSITIVE: confirmed panhandles ---
    "Oklahoma":         1,  # famous western panhandle
    "Idaho":            1,  # northern panhandle (Coeur d'Alene region)
    "Alaska":           1,  # southeastern panhandle (Alexander Archipelago)
    "Maryland":         1,  # western panhandle (Cumberland area)
    "West Virginia":    1,  # eastern & western panhandles
    "Connecticut":      1,  # southwestern panhandle-like protrusion
    "Texas":            1,  # northern panhandle (Amarillo region)
    "Nebraska":         1,  # panhandle in western NE
    "Florida":          1,  # northwestern panhandle (Pensacola area)
    "Kentucky":         1,  # western Jackson Purchase panhandle
    "Virginia":         1,  # eastern shore / narrow western arm

    # --- NEGATIVE: no panhandle ---
    "Colorado":         0,
    "Wyoming":          0,
    "Utah":             0,
    "Nevada":           0,
    "Arizona":          0,
    "New Mexico":       0,
    "Kansas":           0,
    "Iowa":             0,
    "Wisconsin":        0,
    "Minnesota":        0,
    "Illinois":         0,
    "Indiana":          0,
    "Ohio":             0,
    "Michigan":         0,
    "New York":         0,
    "Pennsylvania":     0,
    "New Jersey":       0,
    "Delaware":         0,
    "Rhode Island":     0,
    "Massachusetts":    0,
    "Vermont":          0,
    "New Hampshire":    0,
    "Maine":            0,
    "California":       0,
    "Oregon":           0,
    "Washington":       0,
    "North Dakota":     0,
    "South Dakota":     0,
    "Montana":          0,
    "Hawaii":           0,
    "Louisiana":        0,
    "Mississippi":      0,
    "Alabama":          0,
    "Georgia":          0,
    "South Carolina":   0,
    "North Carolina":   0,
    "Tennessee":        0,
    "Arkansas":         0,
    "Missouri":         0,
}

# World countries (NAME field in naturalearth_lowres / ne_10m_admin_0_countries)
COUNTRY_LABELS = {
    # --- POSITIVE ---
    "Namibia":               1,  # Caprivi Strip / Zambezi Region
    "Gambia":                1,  # entire country is a panhandle into Senegal
    "Afghanistan":           1,  # Wakhan Corridor (northeast)
    "Myanmar":               1,  # Tenasserim / Tanintharyi tail
    "Thailand":              1,  # Malay Peninsula tail (south)
    "Chile":                 1,  # entire country is an extreme panhandle
    "Norway":                1,  # Finnmark narrow coastal arm
    "Russia":                1,  # Kaliningrad (exclave) + Kola peninsula
    "Azerbaijan":            1,  # Nakhchivan exclave arm connection
    "Democratic Republic of the Congo": 1,  # Moanda / Atlantic access corridor
    "Tanzania":              1,  # southwestern Rukwa arm
    "Zambia":                1,  # Caprivi-facing arm
    "Mozambique":            1,  # northwestern arm
    "Pakistan":              1,  # Makran coastal arm

    # --- NEGATIVE ---
    "France":                0,
    "Germany":               0,
    "Spain":                 0,
    "Brazil":                0,
    "Australia":             0,
    "Japan":                 0,
    "China":                 0,
    "India":                 0,
    "Canada":                0,
    "United States of America": 0,  # whole country outline
    "Mexico":                0,
    "Argentina":             0,  # (tapers but not a panhandle)
    "Egypt":                 0,
    "Saudi Arabia":          0,
    "Iran":                  0,
    "Turkey":                0,
    "Ukraine":               0,
    "Poland":                0,
    "Sweden":                0,
    "Finland":               0,
    "Indonesia":             0,
    "South Africa":          0,
    "Kenya":                 0,
    "Ethiopia":              0,
    "Nigeria":               0,
    "Sudan":                 0,
    "Algeria":               0,
    "Morocco":               0,
    "Iraq":                  0,
    "Peru":                  0,
    "Colombia":              0,
    "Venezuela":             0,
    "Bolivia":               0,
    "Paraguay":              0,
    "Uruguay":               0,
    "New Zealand":           0,
    "Philippines":           0,
    "South Korea":           0,
    "Vietnam":               0,
    "Cambodia":              0,
    "Bangladesh":            0,
    "Nepal":                 0,
    "Mongolia":              0,
    "Kazakhstan":            0,
    "Uzbekistan":            0,
    "Turkmenistan":          0,
    "United Kingdom":        0,
    "Ireland":               0,
    "Italy":                 0,
    "Romania":               0,
    "Hungary":               0,
    "Czech Republic":        0,
    "Slovakia":              0,
    "Austria":               0,
    "Switzerland":           0,
    "Belgium":               0,
    "Netherlands":           0,
    "Denmark":               0,
    "Portugal":              0,
    "Greece":                0,
    "Bulgaria":              0,
    "Serbia":                0,
    "Croatia":               0,
}

# Canadian Provinces
CANADA_PROVINCE_LABELS = {
    "Northwest Territories": 1,  # narrow arm toward Yukon
    "British Columbia":      1,  # northern arm (Stikine / Telegraph Creek)
    "Ontario":               1,  # northwestern arm between Lake Superior arms
    "Quebec":                1,  # Ungava / Labrador boundary arm
    "Alberta":               0,
    "Saskatchewan":          0,
    "Manitoba":              0,
    "Yukon":                 0,
    "Nunavut":               0,
    "Nova Scotia":           0,
    "New Brunswick":         0,
    "Prince Edward Island":  0,
    "Newfoundland and Labrador": 0,
}

# Australian States
AUSTRALIA_STATE_LABELS = {
    "South Australia":   1,  # narrow Eyre Peninsula arm + northern arm
    "Queensland":        1,  # Cape York Peninsula arm
    "Western Australia": 0,
    "New South Wales":   0,
    "Victoria":          0,
    "Tasmania":          0,
    "Northern Territory": 0,
}

ALL_LABELS = {
    "us_states":   US_STATE_LABELS,
    "countries":   COUNTRY_LABELS,
    "canada":      CANADA_PROVINCE_LABELS,
    "australia":   AUSTRALIA_STATE_LABELS,
}