"""Information ratio Google Sheets (Drive folder "Mahek Work"): one workbook per category.

Every scheme has its own tab, named "<AMC> (<AMFI code>)", with the same columns:
  A Date | B NAV - Regular Growth | C NIFTY 50 close | D, E daily log growth (fund, NIFTY) | F D − E
  G TE = SQRT(STDEV.P(F over the last 1 year)) × 252 | H fund 1Y return | I NIFTY 1Y return
  J (H − I) × 100 | K Info. ratio = J ÷ G × 100 | L2 avg IR | M2 SD of IR | N row of the date 1 year earlier
The 1-year window runs from the same date one year earlier (or the last trading day before it).
Benchmark for all three categories: NIFTY 50.
Each workbook also has an "IR Summary" tab (latest values for every scheme).

The sheets must be shared as "Anyone with the link → Viewer" so the app can download the CSV.
To add a scheme: add its tab to the workbook, then add "tab name": gid below (gid = the number after
"#gid=" in the tab's URL).
"""

IR_WORKBOOKS = {
    "Large Cap": {
        "sheet_id": "1MnLzb5eDGIBjbFJX0miM3JNLREbPI_FYE_SWvltvwSo",
        "summary_gid": 593803181,
        "tabs": {
            "Aditya Birla SL (103174)": 523083510,
            "Axis (112277)": 318857083,
            "Bajaj Finserv (152780)": 1402946012,
            "Bandhan (108799)": 1169206426,
            "Bank of India (148982)": 1826757585,
            "Baroda BNP Paribas (150185)": 578391602,
            "Canara Robeco (113221)": 1072108073,
            "DSP (101635)": 598764059,
            "Edelweiss (111940)": 1482103693,
            "Franklin India (100471)": 774997418,
            "Groww (116547)": 1817792092,
            "HDFC (102000)": 467398269,
            "HSBC (101594)": 1403832439,
            "ICICI Prudential (108466)": 966519583,
            "Invesco India (112098)": 866628440,
            "ITI (148351)": 1700264911,
            "JioBlackRock (154632)": 1229876564,
            "JM (100219)": 1585711810,
            "Kotak (114458)": 740544918,
            "LIC MF (106871)": 541218106,
            "Mahindra Manulife (146551)": 1421680980,
            "Mirae Asset (107578)": 1439297383,
            "Motilal Oswal (152352)": 1890196152,
            "Nippon India (106235)": 416492927,
            "Parag Parikh (154154)": 1945331854,
            "PGIM India (138308)": 1317520898,
            "Quant (150441)": 1475335591,
            "Samco (153238)": 604902271,
            "SBI (103504)": 471104389,
            "Sundaram (148504)": 692711502,
            "Tata (100475)": 1058007915,
            "Taurus (101209)": 1935465035,
            "Union (141247)": 277455624,
            "UTI (100651)": 1009573446,
            "WhiteOak Capital (150799)": 693309949,
        },
    },
    "Mid Cap": {
        "sheet_id": "15cE2IYuVVtSyrqzM3H0OOOh3aF3ZpBE7iycvCt83hg4",
        "summary_gid": 978303715,
        "tabs": {
            "Aditya Birla SL (101592)": 857700589,
            "Axis (114564)": 1420047812,
            "Bandhan (150402)": 180084218,
            "Bank of India (153726)": 182049373,
            "Baroda BNP Paribas (150209)": 123165549,
            "Canara Robeco (150816)": 450671161,
            "DSP (104481)": 1153266555,
            "Edelweiss (140225)": 1439339526,
            "Franklin India (100473)": 1366113624,
            "HDFC (105758)": 1409825837,
            "Helios (153327)": 938096459,
            "HSBC (151034)": 86847357,
            "ICICI Prudential (102528)": 25805726,
            "Invesco India (105503)": 1966204107,
            "ITI (148732)": 706632053,
            "JM (150812)": 1218261623,
            "Kotak (104908)": 1816109093,
            "LIC MF (152001)": 1793708974,
            "Mahindra Manulife (142109)": 734025138,
            "Mirae Asset (147479)": 706547345,
            "Motilal Oswal (127039)": 117913693,
            "Nippon India (100377)": 2009709051,
            "PGIM India (125305)": 1492514439,
            "Quant (101065)": 2050894225,
            "Samco (154115)": 1523708084,
            "SBI (102941)": 377722109,
            "Sundaram (101539)": 1144648214,
            "Tata (102328)": 107073353,
            "Taurus (100477)": 926992726,
            "The Wealth Company (154479)": 648631417,
            "TrustMF (154211)": 1495684236,
            "Union (148071)": 1379045112,
            "UTI (102394)": 495805911,
            "WhiteOak Capital (150583)": 1218090553,
        },
    },
    "Small Cap": {
        "sheet_id": "1spZnzMVatcp-caOt0SJCCxCMw-rta8gpmHXQpoF951g",
        "summary_gid": 815570955,
        "tabs": {
            "Abakkus (154214)": 1945977254,
            "Aditya Birla SL (105804)": 1363450315,
            "Axis (125350)": 913921535,
            "Bajaj Finserv (153609)": 1931240714,
            "Bandhan (147944)": 871878992,
            "Bank of India (145677)": 1676276368,
            "Baroda BNP Paribas (152130)": 97323321,
            "Canara Robeco (146127)": 1426092506,
            "Carnelian (154785)": 1337398712,
            "DSP (105989)": 317744948,
            "Edelweiss (146193)": 956443004,
            "Franklin India (103360)": 1565735585,
            "Groww (154102)": 692727414,
            "HDFC (130502)": 1219719345,
            "Helios (153909)": 1134951293,
            "HSBC (151133)": 1771937347,
            "ICICI Prudential (106823)": 438214242,
            "Invesco India (145139)": 2006372656,
            "ITI (147920)": 1212145561,
            "JM (152612)": 883281057,
            "Kotak (102875)": 71473774,
            "LIC MF (152003)": 1293788902,
            "Mahindra Manulife (150912)": 2064051742,
            "Mirae Asset (153198)": 1143459455,
            "Motilal Oswal (152232)": 403094972,
            "Nippon India (113177)": 1146335599,
            "PGIM India (149020)": 388172965,
            "Quant (100177)": 1454293511,
            "Quantum (152108)": 1120671331,
            "Samco (153869)": 1469586120,
            "SBI (125494)": 1238948536,
            "Sundaram (100795)": 2144372558,
            "Tata (145208)": 1003660589,
            "The Wealth Company (154268)": 1879529475,
            "TrustMF (152940)": 40109090,
            "Union (129647)": 1965039801,
            "UTI (148617)": 1360781441,
        },
    },
}

IR_CATEGORIES = list(IR_WORKBOOKS)                 # Large Cap, Mid Cap, Small Cap
DEFAULT_IR_CATEGORY = "Large Cap"
DEFAULT_IR_TAB = "Nippon India (106235)"           # the fund the page showed before


def ir_sheet_link(category: str, tab: str = None) -> str:
    wb = IR_WORKBOOKS[category]
    gid = wb["tabs"][tab] if tab in wb["tabs"] else wb["summary_gid"]
    return f"https://docs.google.com/spreadsheets/d/{wb['sheet_id']}/edit#gid={gid}"