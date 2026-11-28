# Results — held-out test set (never trained on)

Same 0.5B model before and after LoRA fine-tuning.

| Group | N | Valid JSON | Exact match | From correct | To correct |
|---|---|---|---|---|---|
| ALL | 201 | 100% → 100% | 8% → 65% | 23% → 82% | 18% → 78% |
| both | 120 | 99% → 100% | 0% → 57% | 0% → 78% | 0% → 72% |
| dest | 30 | 100% → 100% | 0% → 73% | 100% → 97% | 0% → 73% |
| start | 20 | 100% → 100% | 0% → 65% | 0% → 65% | 100% → 90% |
| none | 15 | 100% → 100% | 100% → 100% | 100% → 100% | 100% → 100% |
| hand | 16 | 100% → 100% | 12% → 81% | 12% → 88% | 12% → 88% |

## Answers fine-tuning fixed

- Query: `assalam o alaikum going abro salt works to qayumabad, which buss? bata do`
  - Base: `{"start_stop":"Qayumabad","destination_stop":"Abro Salt"}`
  - Tuned: `{"from": "Abro Salt Works", "to": "Qayumabad"}`
- Query: `bhai khaled bin walid road say abro salt worsk ka buss route dikhao`
  - Base: `{"start_stop": "Khaled Bin Walid Road", "destination_stop": "Abro Salt Work"}`
  - Tuned: `{"from": "Khaled Bin Walid Road", "to": "Abro Salt Works"}`
- Query: `bhai mahtab cniema jaana hai, abhi first chowrangi mein khara hoon`
  - Base: `{"start_stop": "Chowrangi", "destination_stop": "Bhuj"}`
  - Tuned: `{"from": "First Chowrangi", "to": "Mahtab Cinema"}`
- Query: `Surjani Town Sector 5 A/2 se rahri goth jane ka sabse asan tareeqa ?`
  - Base: `{"start": "A/2", "destination": "goth jane"}`
  - Tuned: `{"from": "Surjani Town Sector 5-A/2", "to": "Rahri Goth"}`
- Query: `going univesity to chamra chourangi, which bas? batao`
  - Base: `{"start": "University", "destination": "Chamrani"}`
  - Tuned: `{"from": "Univesity", "to": "Chamra Chourangi"}`
- Query: `fedral b. area block-h chowrangi se Neww Karachi No 3 tak ka safar kesay karein`
  - Base: `{"start_stop": "Chowrangi", "destination_stop": "Neww Karachi No 3"}`
  - Tuned: `{"from": "Fedral B. Area Block-H Chowrangi", "to": "New Karachi No 3"}`
- Query: `assalam o alaikum going sakhi hasan to direct bunder road, which bas? jaldi`
  - Base: `{"start_stop":"Basir","destination_stop":"Kasabdar"}`
  - Tuned: `{"from": "Sakhi Hasan", "to": "Direct Bunder Road"}`
- Query: `ASSALAM O ALAIKUM BHAI PIDC HOUSE JAANA HY, ABHI NADI KINNARA MEIN KHARA HOON PLEASE`
  - Base: `{"start": "KHARAGH", "destination": "KHARAGH"}`
  - Tuned: `{"from": "Nadi Kinara", "to": "PIDC House"}`

## What still fails

- Query: `yaar routes between hussaini sajjadia and kharradar`
  - Expected: `{"from": "Hussaini Sajjadia", "to": "Kharadar"}`
  - Got: `{"from": "Hussaini Sajjadia", "to": "Kharkaradar"}`
- Query: `Sindh Goverment Hospital Sy Haji Camp Bus Mil Jaye Gi? Jaldi`
  - Expected: `{"from": "Sindh Goverment Hospital", "to": "Haji camp"}`
  - Got: `{"from": "Sindh Goverment Hospital", "to": "Haji Camp"}`
- Query: `bhai manghopir police station jaana hai, abhi invarity road mein khara hoon`
  - Expected: `{"from": "Invarity Road", "to": "Manghopir police Station"}`
  - Got: `{"from": "Invarity Road", "to": "Manghopir Police Station"}`
- Query: `yaar city court sy Dbaba Mour bus mil jaye gi?`
  - Expected: `{"from": "City Court", "to": "Dabba Mour"}`
  - Got: `{"from": "City Court", "to": "Dbaba Mour"}`
- Query: `Bhai Bawani Textile Mills Say Nikalna He, Manzil Pareshan Chowk He Please`
  - Expected: `{"from": "Bawani textile mills", "to": "Pareshan Chowk"}`
  - Got: `{"from": "Bawani textile mills", "to": "Paharshan Chowk"}`
- Query: `ROUTES BETWEEN BALDIA COLONY NO. 6 AND MORIAFAQIR GOTH BATAO`
  - Expected: `{"from": "Baldia Colony No. 6", "to": "Moria Faqir Goth"}`
  - Got: `{"from": "Baldia Colony No. 6", "to": "Moriafair院"}`
- Query: `going mansfield street to metroville 3, which bas?`
  - Expected: `{"from": "Mansfield street", "to": "Metroville 3"}`
  - Got: `{"from": "Mansfield Street", "to": "Metroville 3"}`
- Query: `Sir Lawrance Road Pohanchne Kliye Lsabela Se Konsi Gari Pakarun Batao`
  - Expected: `{"from": "Lasbela", "to": "Lawrance Road"}`
  - Got: `{"from": "Lalukhet", "to": "Lawrence Road"}`
- Query: `assalam o alaikum bhai bfufallow colony landhi jana hy, abhi benggali mein khara hoon`
  - Expected: `{"from": "Bengali", "to": "Buffallow Colony Landhi"}`
  - Got: `{"from": "Bengali", "to": "Bifallow Colony Landhi"}`
- Query: `ASSALAM O ALAIKUM MIRA ADAM KHAN ROAD SY PAHLWAN GOTH TK KA SAFAR KESAY KAREIN`
  - Expected: `{"from": "Mira adam Khan Road", "to": "Pahlwan Goth"}`
  - Got: `{"from": "Mira adam Khan Road", "to": "Pahalwan Goth"}`