# prepare-quran-dataset

Preparing and chunking quranic recitation dataset for Automatic Pronunciation Error Correction and Detection for the Holy Quran

## TODO

* [ ] Add `alias_begin_sec` to `Moshaf` to remove un quranic start

## Table of Content

* [Installation](#installation)
    * [Main Package](#main-package)
    * [Frontend](#frontend)
    * [Demo](#demo)
* [Hafs Ways](#أوجه-حفص)
* [Moshaf Attributes Docs](#moshaf-attributes-docs)
* [Model Pruning](#model-pruning)
    * [Quick Start](#pruning-quick-start)
    * [Output](#pruning-output)
    * [Push to Hub](#pruning-push-to-hub)
    * [Advanced: Full Pipeline](#pruning-full-pipeline)
* [FastConformer LiteRT Streaming Export](#fastconformer-litert-streaming-export)

## Description

* This repos is a part of a project to create an AI quranic recitation teacher. in this repo we are building and downloading recitations form the web and organizing them as a training dataset for the project.
* The core database for gathering and annotating the recitations are in `src` dir as `prepare-quran-dataset` pip package along with a frontend in`frontend` directory.
* Our elementary element for building our Quranic dataset is `Moshaf` found in `src/prepare_quran_dataset/construct/data_classes.py` as a pydantic dataclass.
* The `Moshaf` Quranic attributes are listed [here](#moshaf-attributes-docs).

## Installation

We have two components to install:

* Main Package: which have the main dataclasses and the core logic
* Frontend: Which is a streamlit app to interact easily with the main package

### Main Package

1. Install python 3.12 or 3.13 using anaconda or any other option

2. clone the repo

```bash
git clone https://github.com/obadx/prepare-quran-dataset.git
```

3. Install the package. We are installing the package as a regular pip package

```bash
cd prepare-quran-dataset
python -m pip install -e ./
```

`-e` means editable installation

4. Run the unittests as verification

```bash
python -m unittest tests/database_unittest.py 
```

### Frontend

1. Install requirements:

```bash
cd frontend
python -m pip install -r requirements.txt
```

2. Run the app:

```bash
python -m streamlit run streamlit_app.py
```

### Demo

Basics:

https://github.com/user-attachments/assets/a9742b75-985c-4808-9fcb-cc8c0b6ff549





## أوجه حفص

### الكليات

#### 1. التكبير

ثلاث مذاهب:

* التكبير من أول (ألم نشرح) وما بعدها إلي أول (الناس)
* التكبير من آخر (الضحى) وما بعدها إلى آخر (الناس)
* التكبير أول كل سورة سوى براءة (التوبة)

#### 2. المد المنفصل والمتصل

* **المد المنفصل:** له 2و 3و 4و 5 حركات على التفصيل لكل طريق انظر في [المصادر](#المصادر)
* **المد المتصل:** له 4و 5و 6 حركات على التفصيل لك طرق أنظر في المصادر.

#### 3. الساكن قبل الهمز

له ثلاثة أوجه في السكت على (الساكن) و (الواو والياء بعد فتح) قبل الهمز

* عدم السكت
* السكت الخاص: السكت على (أل) و(شيء) و(الساكن المفصول)
* السكت العام: السكت الخاص ويضاف إليه السكت على الساكن الموصول

#### 4. النون الساكنة التنويون عند اللام والراء

له وجهان في إدغام النون والتوين مع اللام والراء إدغاما:

* بغير غنة
* بغنة

-----------------------

### الجزئيات

#### 5. السين والصاد في قوله تعالى: {والله يقبض ويبسط} بالبقرة و {وزادكم في الخلق بسطة} بالأعراف

في كلا الموضعين يوجد طرق بنطق كل واحد منها بال:

* السين
* الصاد  
للتفصيل انظر المصادر

#### 6. السين والصاد في قوله تعالى {أم هم المصيطرون}و {لست عليهم بمصيطر}

في كلا الموضعين يوجد طرق بنطق كل واحد منها بال:

* السين
* الصاد  
للتفصيل انظر المصادر

#### 7. همزة الوصل في قوله تعالى: {آلذكرين} بموضعي الأنعام و{آلآن} موضعي يونس و{آلله} بيونس والنحل

فيها وجهان

* إبدالهما مدا مشبعا (6 حركات)
* تسهيلها بين الهمزة والألف

#### 8. الإدغام وعدمه في قوله تعالى: {يلهث ذلك} بالأعراف

فيها وجهان

* إدغام الثاء في الذال إدغامل كاملا
* إظهار الثاء

#### 9. الإدغام والإظهار في قوله تعالى: {اركب معنا} بهود

فيها وجهان

* إدغام الباء في الميم
* إظهار الباء

#### 10. الإدغام والإظهار في  النون عند الواو من قوله تعالى: {يس والقرآن}و {ن والقلم}

فيها وجهان

* إظهار النون
* إدغام النون في الواو

#### 11. الإشمام والروم (الاختلاس) في قوله تعالى {لا تأمنا على يوسف}

بها وجهان

* إدغام النون مع الإشمام
* تحريك النوننين {تأمَنُنَا} مع الاختلاس أو الروم

#### 12. السكت والإدراج (عدم السكت) في قوله تعالي {عوجا} أول الكهف و{مرقدنا هذا} في يس و{من راق} في القيامة و{بل ران} في المطففين

بكل واحد منها وجهان مع اختلاف الطرق ويرجع [للمصادر](#المصادر): 

* السكت
* الإدراج (عدم السكت)

#### 13. مد ياء العين في قوله تعالى {كهيعص} أول مريم و{حم عسق} أول الشورى

بها ثلاثة أوجه:

* حركتان
* أربع حركات
* ستة حركات (مد مشبع)

#### 14. التفخيم والترقيق في راء {فرق} في الشعراء وصلا

وجهان وصلا:

* تفخيم الراء
* ترقيق الراء

#### 15. إثبات الياء وحذفها وقفا في قوله تعالى {آتان} بالنمل

وجهان وقفا:

* حذف الياء {آتان}
* إثبات الياء {آتاني}

#### 16. حركة الضاد (فتح أو ضم) في قوله تعالى {الله الذي خلقكم من ضعف ثم جعمل من ضعف قوة ثم جعل من بعد قوة ضعفا وشيبة} بالروم

فيها وجهان في الثلاث كلمات

* الفتح
* الضم

#### 17. إثبات الألف وحذفها وقفا في قوله تعالى: {سلاسلا} بسورة الإنسان

فيها وجهان وقفا:

* إثبات الألف {سلاسلا}
* حذف الألف {سلاسل}

#### 18. إدغام القاف في الكاف إدغاما ناقصا أو كاملا {نخلقكم} بالمرسلات

بها وجهان:

* إدغام القا في الكاف إدغاما *كاملا*
* إدغام القاف في الكاف إدغام *ناقصا*


### أوجه لكل طرق حفص

#### 19. ميم آل عمران في قوله تعالى: {الم الله} وصلا

وجهان وصلا ووجه واحد وقفا

* فتح الميم ومدها مدا طبيعيا (حركتان) وصلا
* فتح الميم ومدها مدا مشبعا (6 حركات) وصلا
* الوقوف على الميم ومدها مدا مشبعا (6 حركات)

#### 20. السكت والإدغام في قوله تعالى: {ماليه هلك} بالأحقاف

وجهان:

* إدغام الهاء في الهاء
* السكت على الهاء الأولى

#### 21. الأوجه بين الأنفال والتوبة

ثلاثة أوجه 

* قطع الجميع (الوقف)
* السكت
* الوصل

#### 22. التفخيم والترقيق في الراء في قوله تعالى: {القطر} بسبأ و{مصر} و{نذر} بالقمر و{يسر} و{أن أسر} و {فأسر} وقفا

بكل منها وجهان وقفا:

* التفخيم
* الترقيف  

ويترجح في كل كلمة وجه معين:

* الأرجح في {القطر}: الترقيق
* الأرجح في {مصر}: التفخيم
* الأرجح في {نذر}: التفخيم
* الأرجح في {بسر} بالفجر و{أن أسر} باطه والشعراء و{فأسر} بهود والحجر والدخان وقفا: الترقيق

#### 23. الابتداء بقوله تعالى: {الاسم} في سورة الحجرات

وجهان:

* إثبات ألف الوصل في (أل) :(ءَلِسم)
* حذف ألف الوصل في (أل) : (لِسم)

## تنبيه

معنى وجود أكثر من وجه لا يعنى أن لك الطرق تلك الأوجه كلها ولكن يرجع [للمصادر](#المصادر) لمعرفة الأوجه المحددة كل طريق

## المصادر

* [صريح النص في الأوجه المختلف فيها عند حفص للشيخ الضباع رحمه الله](https://dlib.nyu.edu/files/books/columbia_aco000774/columbia_aco000774_hi.pdf)

----------------------------

## Moshaf Attributes Docs


|Attribute Name|Arabic Name|Values|Default Value|More Info|
|-|-|-|-|-|
|rewaya|الرواية|- `hafs` (`حفص`)<br>||The type of the quran Rewaya.|
|recitation_speed|سرعة التلاوة|- `mujawad` (`مجود`)<br>- `above_murattal` (`فويق المرتل`)<br>- `murattal` (`مرتل`)<br>- `hadr` (`حدر`)<br>|`murattal` (`مرتل`)|The recitation speed sorted from slowest to the fastest سرعة التلاوة مرتبة من الأبطأ إلي الأسرع|
|takbeer|التكبير|- `no_takbeer` (`لا تكبير`)<br>- `beginning_of_sharh` (`التكبير من أول الشرح لأول الناس`)<br>- `end_of_doha` (`التكبير من آخر الضحى لآخر الناس`)<br>- `general_takbeer` (`التكبير أول كل سورة إلا التوبة`)<br>|`no_takbeer` (`لا تكبير`)|The ways to add takbeer (الله أكبر) after Istiaatha (استعاذة) and between end of the surah and beginning of the surah. `no_takbeer`: "لا تكبير" — No Takbeer (No proclamation of greatness, i.e., there is no Takbeer recitation) `beginning_of_sharh`: "التكبير من أول الشرح لأول الناس" — Takbeer from the beginning of Surah Ash-Sharh to the beginning of Surah An-Nas `end_of_dohaf`: "التكبير من آخر الضحى لآخر الناس" — Takbeer from the end of Surah Ad-Duha to the end of Surah An-Nas `general_takbeer`: "التكبير أول كل سورة إلا التوبة" — Takbeer at the beginning of every Surah except Surah At-Tawbah|
|madd_monfasel_len|مد المنفصل|- `2`<br>- `3`<br>- `4`<br>- `5`<br>|| The length of Mad Al Monfasel "مد النفصل" for Hafs Rewaya.|
|madd_mottasel_len|مقدار المد المتصل|- `4`<br>- `5`<br>- `6`<br>|| The length of Mad Al Motasel "مد المتصل" for Hafs.|
|madd_mottasel_waqf|مقدار المد المتصل وقفا|- `4`<br>- `5`<br>- `6`<br>|| The length of Madd Almotasel at pause for Hafs.. Example "السماء".|
|madd_aared_len|مقدار المد العارض|- `2`<br>- `4`<br>- `6`<br>|| The length of Mad Al Aared "مد العارض للسكون".|
|madd_alleen_len|مقدار مد اللين|- `2`<br>- `4`<br>- `6`<br>|`None`|The length of the Madd al-Leen when stopping at the end of a word (for a sakin waw or ya preceded by a letter with a fatha) should be less than or equal to the length of Madd al-'Arid (the temporary stretch due to stopping). **Default Value is equal to `madd_aared_len`**. مقدرا مع اللين عن القوف (للواو الساكنة والياء الساكنة وقبلها حرف مفتوح) ويجب أن يكون مقدار مد اللين أقل من أو يساوي مع العارض|
|ghonna_lam_and_raa|غنة اللام و الراء|- `ghonna` (`غنة`)<br>- `no_ghonna` (`لا غنة`)<br>|`no_ghonna` (`لا غنة`)|The ghonna for merging (Idghaam) noon with Lam and Raa for Hafs.|
|meem_aal_imran|ميم آل عمران في قوله تعالى: {الم الله} وصلا|- `waqf` (`وقف`)<br>- `wasl_2` (`فتح الميم ومدها حركتين`)<br>- `wasl_6` (`فتح الميم ومدها ستة حركات`)<br>|`waqf` (`وقف`)|The ways to recite the word meem Aal Imran (الم الله) at connected recitation. `waqf`: Pause with a prolonged madd (elongation) of 6 harakat (beats). `wasl_2` Pronounce "meem" with fathah (a short "a" sound) and stretch it for 2 harakat. `wasl_6` Pronounce "meem" with fathah and stretch it for 6 harakat.|
|madd_yaa_alayn_alharfy|مقدار   المد اللازم الحرفي للعين|- `2`<br>- `4`<br>- `6`<br>|`6`| The length of Lzem Harfy of Yaa in letter Al-Ayen Madd "المد الحرفي اللازم لحرف العين" in surar: Maryam "مريم", AlShura "الشورى".|
|saken_before_hamz|الساكن قبل الهمز|- `tahqeek` (`تحقيق`)<br>- `general_sakt` (`سكت عام`)<br>- `local_sakt` (`سكت خاص`)<br>|`tahqeek` (`تحقيق`)|The ways of Hafs for saken before hamz. "The letter with sukoon before the hamzah (ء)".And it has three forms: full articulation (`tahqeeq`), general pause (`general_sakt`), and specific pause (`local_skat`).|
|sakt_iwaja|السكت عند عوجا في الكهف|- `sakt` (`سكت`)<br>- `waqf` (`وقف`)<br>- `idraj` (`إدراج`)<br>|`waqf` (`وقف`)|The ways to recite the word "عوجا" (Iwaja). `sakt` means slight pause. `idraj` means not `sakt`. `waqf`:  means full pause, so we can not determine weither the reciter uses `sakt` or `idraj` (no sakt).|
|sakt_marqdena|السكت عند مرقدنا  في يس|- `sakt` (`سكت`)<br>- `waqf` (`وقف`)<br>- `idraj` (`إدراج`)<br>|`waqf` (`وقف`)|The ways to recite the word "مرقدنا" (Marqadena) in Surat Yassen. `sakt` means slight pause. `idraj` means not `sakt`. `waqf`:  means full pause, so we can not determine weither the reciter uses `sakt` or `idraj` (no sakt).|
|sakt_man_raq|السكت عند  من راق في القيامة|- `sakt` (`سكت`)<br>- `waqf` (`وقف`)<br>- `idraj` (`إدراج`)<br>|`sakt` (`سكت`)|The ways to recite the word "من راق" (Man Raq) in Surat Al Qiyama. `sakt` means slight pause. `idraj` means not `sakt`. `waqf`:  means full pause, so we can not determine weither the reciter uses `sakt` or `idraj` (no sakt).|
|sakt_bal_ran|السكت عند  بل ران في  المطففين|- `sakt` (`سكت`)<br>- `waqf` (`وقف`)<br>- `idraj` (`إدراج`)<br>|`sakt` (`سكت`)|The ways to recite the word "بل ران" (Bal Ran) in Surat Al Motaffin. `sakt` means slight pause. `idraj` means not `sakt`. `waqf`:  means full pause, so we can not determine weither the reciter uses `sakt` or `idraj` (no sakt).|
|sakt_maleeyah|وجه  قوله تعالى {ماليه هلك} بالحاقة|- `sakt` (`سكت`)<br>- `waqf` (`وقف`)<br>- `idgham` (`إدغام`)<br>|`waqf` (`وقف`)|The ways to recite the word {ماليه هلك} in Surah Al-Ahqaf. `sakt` means slight pause. `idgham` Assimilation of the letter 'Ha' (ه) into the letter 'Ha' (ه) with complete assimilation.`waqf`:  means full pause, so we can not determine weither the reciter uses `sakt` or `idgham`.|
|between_anfal_and_tawba|وجه بين الأنفال والتوبة|- `waqf` (`وقف`)<br>- `sakt` (`سكت`)<br>- `wasl` (`وصل`)<br>|`waqf` (`وقف`)|The ways to recite end of Surah Al-Anfal and beginning of Surah At-Tawbah.|
|noon_and_yaseen|الإدغام والإظهار في النون عند الواو من قوله تعالى: {يس والقرآن}و {ن والقلم}|- `izhar` (`إظهار`)<br>- `idgham` (`إدغام`)<br>|`izhar` (`إظهار`)|Weither to merge noon of both: {يس} and {ن} with (و) "`idgham`" or not "`izhar`".|
|yaa_ataan| إثبات الياء وحذفها وقفا في قوله تعالى {آتان} بالنمل|- `wasl` (`وصل`)<br>- `hadhf` (`حذف`)<br>- `ithbat` (`إثبات`)<br>|`wasl` (`وصل`)|The affirmation and omission of the letter 'Yaa' in the pause of the verse {آتاني} in Surah An-Naml.`wasl`: means connected recitation without pasuding as (آتانيَ).`hadhf`: means deletion of letter (ي) at puase so recited as (آتان).`ithbat`: means confirmation reciting letter (ي) at puase as (آتاني).|
|start_with_ism|وجه البدأ بكلمة {الاسم} في سورة الحجرات|- `wasl` (`وصل`)<br>- `lism` (`لسم`)<br>- `alism` (`ألسم`)<br>|`wasl` (`وصل`)|The ruling on starting with the word {الاسم} in Surah Al-Hujurat.`lism` Recited as (لسم) at the beginning. `alism` Recited as (ألسم). ath the beginning`wasl`: means completing recitaion without paussing as normal, So Reciting is as (بئس لسم).|
|yabsut|السين والصاد في قوله تعالى: {والله يقبض ويبسط} بالبقرة|- `seen` (`سين`)<br>- `saad` (`صاد`)<br>|`seen` (`سين`)|The ruling on pronouncing `seen` (س) or `saad` (ص) in the verse {والله يقبض ويبسط} in Surah Al-Baqarah.|
|bastah|السين والصاد في قوله تعالى:  {وزادكم في الخلق بسطة} بالأعراف|- `seen` (`سين`)<br>- `saad` (`صاد`)<br>|`seen` (`سين`)|The ruling on pronouncing `seen` (س) or `saad` (ص ) in the verse {وزادكم في الخلق بسطة} in Surah Al-A'raf.|
|almusaytirun|السين والصاد في قوله تعالى {أم هم المصيطرون} بالطور|- `seen` (`سين`)<br>- `saad` (`صاد`)<br>|`saad` (`صاد`)|The pronunciation of `seen` (س) or `saad` (ص ) in the verse {أم هم المصيطرون} in Surah At-Tur.|
|bimusaytir|السين والصاد في قوله تعالى:  {لست عليهم بمصيطر} بالغاشية|- `seen` (`سين`)<br>- `saad` (`صاد`)<br>|`saad` (`صاد`)|The pronunciation of `seen` (س) or `saad` (ص ) in the verse {لست عليهم بمصيطر} in Surah Al-Ghashiyah.|
|tasheel_or_madd|همزة الوصل في قوله تعالى: {آلذكرين} بموضعي الأنعام و{آلآن} موضعي يونس و{آلله} بيونس والنمل|- `tasheel` (`تسهيل`)<br>- `madd` (`مد`)<br>|`madd` (`مد`)| Tasheel of Madd "وجع التسهيل أو المد" for 6 words in The Holy Quran: "ءالذكرين", "ءالله", "ءائن".|
|yalhath_dhalik|الإدغام وعدمه في قوله تعالى: {يلهث ذلك} بالأعراف|- `izhar` (`إظهار`)<br>- `idgham` (`إدغام`)<br>- `waqf` (`وقف`)<br>|`idgham` (`إدغام`)|The assimilation (`idgham`) and non-assimilation (`izhar`) in the verse {يلهث ذلك} in Surah Al-A'raf. `waqf`: means the rectier has paused on (يلهث)|
|irkab_maana|الإدغام والإظهار في قوله تعالى: {اركب معنا} بهود|- `izhar` (`إظهار`)<br>- `idgham` (`إدغام`)<br>- `waqf` (`وقف`)<br>|`idgham` (`إدغام`)|The assimilation and clear pronunciation in the verse {اركب معنا} in Surah Hud.This refers to the recitation rules concerning whether the letter "Noon" (ن) is assimilated into the following letter or pronounced clearly when reciting this specific verse. `waqf`: means the rectier has paused on (اركب)|
|noon_tamnna| الإشمام والروم (الاختلاس) في قوله تعالى {لا تأمنا على يوسف}|- `ishmam` (`إشمام`)<br>- `rawm` (`روم`)<br>|`ishmam` (`إشمام`)|The nasalization (`ishmam`) or the slight drawing (`rawm`) in the verse {لا تأمنا على يوسف}|
|harakat_daaf|حركة الضاد (فتح أو ضم) في قوله تعالى {ضعف} بالروم|- `fath` (`فتح`)<br>- `dam` (`ضم`)<br>|`fath` (`فتح`)|The vowel movement of the letter 'Dhad' (ض) (whether with `fath` or `dam`) in the word {ضعف} in Surah Ar-Rum.|
|alif_salasila|إثبات الألف وحذفها وقفا في قوله تعالى: {سلاسلا} بسورة الإنسان|- `hadhf` (`حذف`)<br>- `ithbat` (`إثبات`)<br>- `wasl` (`وصل`)<br>|`wasl` (`وصل`)|Affirmation and omission of the 'Alif' when pausing in the verse {سلاسلا} in Surah Al-Insan.This refers to the recitation rule regarding whether the final "Alif" in the word "سلاسلا" is pronounced (affirmed) or omitted when pausing (waqf) at this word during recitation in the specific verse from Surah Al-Insan. `hadhf`: means to remove alif (ا) during puase as (سلاسل) `ithbat`: means to recite alif (ا) during puase as (سلاسلا) `wasl` means completing the recitation as normal without pausing, so recite it as (سلاسلَ وأغلالا)|
|idgham_nakhluqkum|إدغام القاف في الكاف إدغاما ناقصا أو كاملا {نخلقكم} بالمرسلات|- `idgham_kamil` (`إدغام كامل`)<br>- `idgham_naqis` (`إدغام ناقص`)<br>|`idgham_kamil` (`إدغام كامل`)|Assimilation of the letter 'Qaf' into the letter 'Kaf,' whether incomplete (`idgham_naqis`) or complete (`idgham_kamil`), in the verse {نخلقكم} in Surah Al-Mursalat.|
|raa_firq|التفخيم والترقيق في راء {فرق} في الشعراء وصلا|- `waqf` (`وقف`)<br>- `tafkheem` (`تفخيم`)<br>- `tarqeeq` (`ترقيق`)<br>|`tafkheem` (`تفخيم`)|Emphasis and softening of the letter 'Ra' in the word {فرق} in Surah Ash-Shu'ara' when connected (wasl).This refers to the recitation rules concerning whether the letter "Ra" (ر) in the word "فرق"  is pronounced with emphasis (`tafkheem`) or softening (`tarqeeq`) when reciting the specific verse from Surah Ash-Shu'ara' in connected speech. `waqf`: means pasuing so we only have one way (tafkheem of Raa)|
|raa_alqitr|التفخيم والترقيق في راء {القطر} في سبأ وقفا|- `wasl` (`وصل`)<br>- `tafkheem` (`تفخيم`)<br>- `tarqeeq` (`ترقيق`)<br>|`wasl` (`وصل`)|Emphasis and softening of the letter 'Ra' in the word {القطر} in Surah Saba' when pausing (waqf).This refers to the recitation rules regarding whether the letter "Ra" (ر) in the word "القطر" is pronounced with emphasis (`tafkheem`) or softening (`tarqeeq`) when pausing at this word in Surah Saba'. `wasl`: means not pasuing so we only have one way (tarqeeq of Raa)|
|raa_misr|التفخيم والترقيق في راء {مصر} في يونس وموضعي يوسف والزخرف  وقفا|- `wasl` (`وصل`)<br>- `tafkheem` (`تفخيم`)<br>- `tarqeeq` (`ترقيق`)<br>|`wasl` (`وصل`)|Emphasis and softening of the letter 'Ra' in the word {مصر} in Surah Yunus, and in the locations of Surah Yusuf and Surah Az-Zukhruf when pausing (waqf).This refers to the recitation rules regarding whether the letter "Ra" (ر) in the word "مصر" is pronounced with emphasis (`tafkheem`) or softening (`tarqeeq`) at the specific pauses in these Surahs. `wasl`: means not pasuing so we only have one way (tafkheem of Raa)|
|raa_nudhur|التفخيم والترقيق  في راء {نذر} بالقمر وقفا|- `wasl` (`وصل`)<br>- `tafkheem` (`تفخيم`)<br>- `tarqeeq` (`ترقيق`)<br>|`tafkheem` (`تفخيم`)|Emphasis and softening of the letter 'Ra' in the word {نذر} in Surah Al-Qamar when pausing (waqf).This refers to the recitation rules regarding whether the letter "Ra" (ر) in the word "نذر" is pronounced with emphasis (`tafkheem`) or softening (`tarqeeq`) when pausing at this word in Surah Al-Qamar. `wasl`: means not pasuing so we only have one way (tarqeeq of Raa)|
|raa_yasr|التفخيم والترقيق في راء {يسر} بالفجر و{أن أسر} بطه والشعراء و{فأسر} بهود والحجر والدخان  وقفا|- `wasl` (`وصل`)<br>- `tafkheem` (`تفخيم`)<br>- `tarqeeq` (`ترقيق`)<br>|`tarqeeq` (`ترقيق`)|Emphasis and softening of the letter 'Ra' in the word {يسر} in Surah Al-Fajr when pausing (waqf).This refers to the recitation rules regarding whether the letter "Ra" (ر) in the word "يسر" is pronounced with emphasis (`tafkheem`) or softening (`tarqeeq`) when pausing at this word in Surah Al-Fajr. `wasl`: means not pasuing so we only have one way (tarqeeq of Raa)|
|meem_mokhfah|هل الميم مخفاة أو مدغمة|- `meem` (`ميم`)<br>- `ikhfaa` (`إخفاء`)<br>|`ikhfaa` (`إخفاء`)|This is not a standrad Hafs way but a disagreement between schoolars in our century how to pronounc Ikhfaa for meem. Some schoolars do full merging `إدام` and the other open the leaps a little bit `إخفاء`. We did not want to add this but some of the best reciters disagree about this|


> [!NOTE]
> This documentation is auto generated using `python generate_moshaf_docs.py`.

---

## Model Pruning

Structured width pruning for Wav2Vec2-XLS-R-300M encoder models. Prunes the model's hidden size, FFN intermediate size, and attention heads to a smaller architecture while preserving compatibility with the HuggingFace `transformers` API.

| Dimension | Original | Target |
|-----------|----------|--------|
| `hidden_size` | 1024 | 384 |
| `intermediate_size` | 4096 | 1536 |
| `num_attention_heads` | 16 | 6 |

Uses weight-magnitude importance scoring to determine which neurons/heads/dimensions to keep, with balanced pruning across the positional convolution groups for the hidden size reduction.

### Pruning Quick Start

```bash
# Prune the model locally
uv run python prune_w2v2_width.py \
    --model-id facebook/wav2vec2-xls-r-300m \
    --output-dir ./pruned-model

# Verify it loads correctly
uv run python -c "
from transformers import Wav2Vec2ForPreTraining, AutoFeatureExtractor
m = Wav2Vec2ForPreTraining.from_pretrained('./pruned-model')
p = AutoFeatureExtractor.from_pretrained('./pruned-model')
print(m.config.hidden_size, m.config.intermediate_size, m.config.num_attention_heads)
"
```

### Pruning Output

```
./pruned-model/
    config.json              # Updated with pruned dimensions
    model.safetensors         # Pruned weights (HF-compatible)
    preprocessor_config.json  # Copied from source model
    pruning_summary.json      # Pruning metadata
```

The pruned model is fully compatible with `Wav2Vec2ForPreTraining.from_pretrained()` and can be used for downstream fine-tuning with CTC heads.

### Pruning Push to Hub

```bash
uv run python prune_w2v2_width.py \
    --model-id facebook/wav2vec2-xls-r-300m \
    --output-dir ./pruned-model \
    --hf-token hf_... \
    --push-to-hub your-username/wav2vec2-xlsr-300m-384
```

### CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--model-id` | `facebook/wav2vec2-xls-r-300m` | Source HuggingFace model |
| `--output-dir` | `./pruned_w2v2` | Output directory |
| `--hidden-size` | `384` | Target hidden size |
| `--intermediate-size` | `1536` | Target FFN intermediate size |
| `--num-attention-heads` | `6` | Target attention heads |
| `--device` | `cpu` | Device for any tensor ops |
| `--hf-token` | — | HuggingFace token (for push) |
| `--push-to-hub` | — | Repository ID to push to |
| `--strip-pretrain-heads` | `True` | Remove quantizer/project heads |
| `--no-strip-pretrain-heads` | — | Keep pretraining heads |

### Advanced: Full Pipeline

For more advanced pruning (with layer depth pruning, KD-guided importance scoring, and calibration data), see the full pruning pipeline:

```bash
uv run python w2v_pruning_pipeline.py --head_target 6 --ffn_target 1536 --hidden_target 384
```

---

## Training

The training script uses `accelerate` and is configured via a YAML file.

### Quick Start

```bash
accelerate launch train.py
```

### CLI Arguments

| Argument | Default | Description |
|---|---|---|
| `--config` | `./train_config.yml` | Path to training config YAML |
| `--push-to-hub` | `false` | Push model to HuggingFace Hub after training |

### Config Reference (`train_config.yml`)

| Field | Default | Description |
|---|---|---|
| `train_moshaf_ids` | — | List of moshaf IDs for training |
| `test_moshaf_ids` | `null` | List of moshaf IDs for testing |
| `loss_weights` | — | Per-level loss weights |
| `dropout` | `0.0` | Dropout for attention, hidden, and feature projection layers |
| `num_hidden_layers` | `24` | Number of transformer encoder layers |
| `hidden_size` | `1024` | Dimensionality of encoder layers |
| `output_hidden_size` | `null` | Output dimensionality (defaults to `hidden_size`) |
| `intermediate_size` | `4096` | Feed-forward layer dimensionality |
| `num_attention_heads` | `16` | Number of attention heads per layer |
| `num_epochs` | `1` | Number of training epochs |
| `learning_rate` | `5e-5` | Learning rate |
| `per_device_train_batch_size` | `128` | Per-device training batch size |
| `pre_device_eval_batch_size` | `128` | Per-device evaluation batch size |
| `output_dir` | `"./results"` | Directory to save checkpoints and logs |
| `seed` | `42` | Random seed |
| `augment_prob` | `0.4` | Augmentation probability |
| `max_audio_seconds` | `35.0` | Max audio length (seconds) |
| `devset_ratio` | `0.1` | Validation split ratio |
| `save_every` | `0.2` | Save/eval interval (fraction of epoch) |
| `weight_decay` | `0.01` | Weight decay |
| `warmup_ratio` | `0.2` | Warmup ratio |
| `metric_for_bet_model` | `"average_per"` | Metric for best model selection |
| `greater_is_better` | `false` | Whether higher metric is better |
| `hub_model_id` | — | HuggingFace Hub model ID |
| `wandb_project_name` | — | Weights & Biases project name |
| `gradient_checkpoiniting` | `false` | Enable gradient checkpointing |

### Resuming Training

If the `output_dir` contains checkpoint directories (`checkpoint-*`), training automatically resumes from the latest checkpoint.

### Examples

```bash
# Train with a custom config
accelerate launch train.py --config my_config.yml

# Train and push the best model to the Hub
accelerate launch train.py --push-to-hub

# Full custom run
accelerate launch train.py --config my_config.yml --push-to-hub
```

---

## FastConformer LiteRT Streaming Export

`export_fastconformer_to_litert.py` exports the cache-aware FastConformer as
streaming LiteRT models. The model graph keeps the attention and convolution
caches as explicit inputs and outputs, so the same graph works for real-time
chunking and for offline inference (offline simply loops over chunks).

### Install

The LiteRT dependencies use the nightly packages pinned in `pyproject.toml`.
Install everything with:

```bash
uv sync --all-extras
```

### Export

```bash
uv run --extra nemo --extra litert python export_fastconformer_to_litert.py \
    --model-id ./results-fastconformer-base-v1/checkpoint-2180265 \
    --output-dir ./fastconformer-litert
```

Useful arguments:

| Argument | Default | Description |
|---|---|---|
| `--model-id` | `results-fastconformer-base-v1/checkpoint-2180265` | HF model id or local checkpoint |
| `--output-dir` | `./fastconformer-litert` | Output directory |
| `--prefix` | `fastconformer` | Output filename prefix |

### Outputs

| File | Approx. size | Description |
|---|---:|---|
| `fastconformer_streaming_processor_f32.tflite` | 1.2 MB | fp32 log-mel processor, 8,680-sample input (8,560 chunk + 120 front pad), RFFT2D |
| `fastconformer_streaming_f32.tflite` | 411 MB | fp32 streaming model |
| `fastconformer_streaming_int8.tflite` | 115 MB | dynamic int8 weights, `pre_encode` kept fp32 |

The script writes new `*_streaming_*` files. The old offline artifacts
(`fastconformer_offline_*` and the 20 s processor) are left untouched.

### Push to Hugging Face

```bash
uv run --extra nemo --extra litert python export_fastconformer_to_litert.py \
    --push-to-hub \
    --repo-id obadx/muaalem-fastconformer-base-v1
```

`HF_TOKEN` is read from `.env`. The push uploads the processor, fp32 model,
int8 model, and `LITERT_STREAMING.md`. Existing model weights and result files
in the repo are not touched.

### Streaming interface

| Input | Shape | Dtype |
|---|---|---|
| `mel` | `(1, 80, 57)` | float32 |
| `cache_last_channel` | `(17, 1, 78, 512)` | float32 |
| `cache_last_time` | `(17, 1, 512, 8)` | float32 |
| `cache_last_channel_len` | `(1,)` | int32 |

| Output | Shape |
|---|---|
| 11 CTC logits | `(1, 13, vocab_size)` |
| encoder length | `(1,)` |
| updated caches | same shapes as the cache inputs |

The CTC output order follows `model.level_to_lm_head`. The export script prints
the exact input/output signature after conversion.

Chunking:

- processor chunk: **8,560 samples + 120 front pad = 8,680 samples**
- processor output: **55 mel frames**
- middle chunks keep **52 frames**, advance **8,320 samples = 52 frames**
- first model chunk: **8 zero mel frames + 49 real frames**
- steady state: **5-frame overlap + 52 new frames**
- total model input: **57 mel frames**
- each step emits **13 encoder frames**

The processor chunking follows the proven `StreamingProcessorMath` from
`tests/test_streaming_processor.py` (`drop_start=2`, `drop_end=1`). The mel FFT
is exported as `RFFT2D` + `COMPLEX_ABS`, which makes the full-chunk mel match
the offline processor at about `1e-6`. The final partial chunk is padded to the
fixed 8,680-sample input, so its final mel frame is the only remaining edge
case. The 8-frame warm-up is only there to reuse one fixed-shape graph for the
first chunk. The processor output is fp32 and the int8 model keeps the
`pre_encode` subsampling front-end in fp32.

### Validation

Run the full qdat_bench comparison:

```bash
uv run --all-extras python tests/test_fastconformer_litert_parity.py
```

It runs all 159 qdat_bench samples through:

- the PyTorch model,
- the exported fp32 streaming model,
- the exported int8 streaming model,

with both greedy decoding and CTC beam search (`beam_size=30`). It also compares
the exported streaming processor against the torch offline processor and reports
the mel difference. The recognition metrics are for the **phonemes head only**.

| Argument | Default | Description |
|---|---|---|
| `--num-samples` | `0` (all) | Positive value runs a random subset |
| `--beam-size` | `30` | Beam search width |
| `--no-beam` | off | Greedy decoding only |
| `--print-samples` | off | Print the full per-sample table |
| `--output-json` | `fastconformer-litert/qdat_bench_results.json` | JSON report path |

The JSON contains per-sample greedy and beam results, decoded phoneme strings,
pairwise edit distances, exact-match flags, and aggregate summaries.

### Update the HF model card

The model card, QML v1 license, notice, and streaming analysis are updated by a
separate script:

```bash
# inspect the generated README first
uv run --all-extras python update_hf_model_repo.py --dry-run

# upload README.md, LICENSE, NOTICE, and STREAMING_ANALYSIS.md
uv run --all-extras python update_hf_model_repo.py
```

It uploads only documentation and license files; model weights and existing
evaluation JSON files are preserved.

Full results and metric definitions are in
[`docs/streaming_analysis.md`](docs/streaming_analysis.md).

