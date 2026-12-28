# Gemini against Run A v2 on 15 prompts

15 of the 60 evaluation prompts (8 Urdu, 7 English; 6 QA, 4 summarisation, 5 translation), all with a reference answer.
Gemini answered through `final_project/demo/gemini_backend.py` (Gemini flash, the demo's settings: reply in the question's language, 2 to 5 sentences).
Run A v2 answers are the ones made on Kaggle (greedy, repetition penalty 1.15, 384 new tokens).
chrF uses the evaluation's function (`final_project.eval.metrics.chrf`) against the reference; here it is computed for QA too, while the main evaluation table uses it only for summarisation and translation.
Made with `python -m final_project.retrain.gemini_compare`; the answers are in `gemini_answers.jsonl` and `gemini_comparison.json`.

## Summary

| | Gemini | Run A v2 |
|---|---|---|
| Mean chrF (15 prompts) | 63.0 | 15.5 |
| Correct answers (by reading) | 15 of 15 | 0 of 15 |
| Reply in the expected language | 15 of 15 | 13 of 15 |
| Stopped by itself | all (short answers) | 0 of 15 |

Run A v2 never got a whole answer right. In en-qa-01 the first sentence is right but the rest adds false facts, and in the four summaries it mostly copies the passage.

## Per prompt

| Prompt | Task | chrF Gemini | chrF Run A v2 | Gemini | Run A v2 |
|---|---|---|---|---|---|
| ur-qa-01 | qa | 54.9 | 11.4 | Correct (Islamabad). | Wrong: says the capital is India (بھارت), then repeats "Answer:" lines. |
| ur-qa-04 | qa | 73.0 | 12.1 | Correct (Karachi). | Wrong: says Basra, Iran, then a long row of dots. |
| ur-qa-07 | qa | 62.7 | 18.5 | Correct, matches the reference. | Wrong: unrelated, made-up text. |
| ur-sum-01 | summarization | 51.6 | 49.5 | Correct two-sentence summary. | Copies the passage almost word for word instead of summarising; does not stop. |
| ur-sum-04 | summarization | 40.6 | 42.3 | Correct two-sentence summary. | Copies the passage closely instead of summarising; does not stop. |
| ur-tr-01 | translation | 100.0 | 4.9 | Exact match with the reference. | Wrong meaning (about tea and water), then junk ("FilterWhere", page numbers). |
| ur-tr-04 | translation | 100.0 | 6.5 | Exact match with the reference. | Wrong meaning; an English version of the sentence shows up inside the junk that follows. |
| ur-tr-07 | translation | 87.2 | 12.4 | Correct. | Wrong facts (a "Greek region", Australia), then a made-up URL. |
| en-qa-01 | qa | 51.1 | 7.4 | Correct. | First sentence names Islamabad, but adds false facts (Punjab province, border with Afghanistan and India). |
| en-qa-04 | qa | 51.7 | 5.4 | Correct (seven). | Wrong: says 6 continents. |
| en-qa-07 | qa | 54.1 | 4.5 | Correct (Ravi). | Wrong: says the Indus. |
| en-sum-01 | summarization | 45.1 | 27.7 | Good two-sentence summary. | Bullet list that mostly repeats the passage; not two sentences. |
| en-sum-04 | summarization | 44.3 | 21.1 | Good two-sentence summary. | Partly right, but bullets and a wrong detail ("NSF-funded"). |
| en-tr-01 | translation | 66.8 | 5.3 | Correct. | Wrong meaning ("morning chorus"), then repeats variants. |
| en-tr-04 | translation | 61.9 | 3.3 | Correct. | Wrong meaning ("made the game fair"), then repeats weather sentences. |

## Answers side by side

Run A v2 answers are cut at 300 characters; the full text is in the Kaggle answers.

### ur-qa-01 (ur, qa)

**Prompt:** پاکستان کا دارالحکومت کون سا شہر ہے؟

**Reference:** پاکستان کا دارالحکومت اسلام آباد ہے۔

**Gemini:** پاکستان کا دارالحکومت اسلام آباد ہے۔ یہ شہر ملک کے شمال میں واقع ہے اور 1960ء میں کراچی کی جگہ پاکستان کا دارالحکومت بنا۔ یہ اپنی خوبصورتی اور باقاعدہ منصوبہ بندی کے لیے جانا جاتا ہے۔

**Run A v2:** پاکستان کا دارالحکومت بھارت ہے۔ """", 应用查看: پاکستان کی اولین ریاست، جس میں قائد اعظم محمد علی جناح نے حکومت کی تھی۔ Answer: بھارت Answer: پاکستان Answer: قائد اعظم Answer: محمد علی جناح Answer: بھارت Answer: پاکستان Answer: قائد اعظم Answer: محمد علی جناح Answer: بھارت Answer: پاکستان Answer: قائد ا…

### ur-qa-04 (ur, qa)

**Prompt:** قائداعظم محمد علی جناح کس شہر میں پیدا ہوئے تھے؟

**Reference:** قائداعظم محمد علی جناح کراچی میں پیدا ہوئے تھے۔

**Gemini:** قائد اعظم محمد علی جناح کراچی کے شہر میں پیدا ہوئے تھے۔ ان کی پیدائش 25 دسمبر 1876ء کو کراچی کے مقام پر ہوئی تھی۔

**Run A v2:** قائداعظم محمد علی جناح ایران کے شہر بصرہ میں پیدا ہوئے تھے۔ … ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ..…

### ur-qa-07 (ur, qa)

**Prompt:** ضیائی تالیف کیا ہے؟ دو یا تین جملوں میں وضاحت کریں۔

**Reference:** ضیائی تالیف وہ عمل ہے جس میں سبز پودے سورج کی روشنی، پانی اور کاربن ڈائی آکسائیڈ سے اپنی خوراک یعنی گلوکوز بناتے ہیں۔ اس عمل میں آکسیجن خارج ہوتی ہے۔

**Gemini:** ضیائی تالیف (Photosynthesis) وہ عمل ہے جس کے ذریعے پودے سورج کی روشنی، پانی اور کاربن ڈائی آکسائیڈ کا استعمال کر کے اپنی خوراک (گلوکوز) تیار کرتے ہیں۔ اس عمل کے دوران آکسیجن خارج ہوتی ہے جو تمام جانداروں کی زندگی کے لیے ضروری ہے۔ یہ عمل پودوں کے پتوں میں موجود کلوروفل کی موجودگی میں ہوتا ہے۔

**Run A v2:** پھول پکڑنے والے اور بچوں کی خوشبو سبزیوں کی نشاندہی کرتے وقت ضیاءت کا اظہار کرنے والا گناہ ہوتا ہے۔ یہ غیر قانونی اور غیر اخلاقی عمل ہے۔ یہ آج بھی مستند ذمہ داریوں کی بنیاد رکھتا ہے۔ آئیڈیلیشن، صحت مند زبان، اور محبت کی علامات کا استعمال کرو۔ اس لیے یہ ضیاءت کسی بھی طرح کی حالت میں نقصان دہ ہے۔ دوسر…

### ur-sum-01 (ur, summarization)

**Prompt:** درج ذیل متن کا دو جملوں میں خلاصہ لکھیں: اردو برصغیر کی ایک اہم زبان ہے جو کئی صدیوں میں مختلف زبانوں کے میل جول سے وجود میں آئی۔ اس میں فارسی، عربی، ترکی اور مقامی بولیوں کے بہت سے الفاظ شامل ہیں۔ مغلیہ دور میں یہ زبان لشکروں اور بازاروں میں بولی جاتی تھی اور آہستہ آہستہ ادب کی زبان بن گئی۔ میر، غالب اور اقبال جیسے شاعروں نے اسے بلند مقام دیا۔ آج اردو پاکستان کی قومی زبان ہے اور دنیا بھر میں کروڑوں لوگ اسے بولتے اور سمجھتے ہیں۔

**Reference:** اردو فارسی، عربی، ترکی اور مقامی بولیوں کے میل سے بنی اور مغلیہ دور میں ادب کی زبان بن گئی۔ آج یہ پاکستان کی قومی زبان ہے اور کروڑوں لوگ اسے بولتے ہیں۔

**Gemini:** اردو برصغیر میں مختلف زبانوں کے میل جول سے وجود میں آئی جو وقت کے ساتھ ایک ترقی یافتہ ادبی زبان بن گئی۔ آج یہ پاکستان کی قومی زبان ہے جسے دنیا بھر میں کروڑوں لوگ بولتے اور سمجھتے ہیں۔

**Run A v2:** اردو برصغیر کی ایک اہم زبان ہے جو کئی صدیوں میں مختلف زبانوں کے میل جول سے وجود میں آئی۔ اس میں فارسی، عربی، ترکی اور مقامی بولیوں کے بہت سے الفاظ شامل ہیں۔ مغلیہ دور میں یہ زبان لشکروں اور بازاروں میں بولی جاتی تھی اور آہستہ آہستہ ادب کی زبان بن گئی۔ میر، غالب اور اقبال جیسے شاعروں نے اسے بلند مقام…

### ur-sum-04 (ur, summarization)

**Prompt:** درج ذیل متن کا دو جملوں میں خلاصہ لکھیں: آج کل بچے روزانہ کئی گھنٹے موبائل فون پر گزارتے ہیں۔ ڈاکٹروں کے مطابق اسکرین کا زیادہ استعمال آنکھوں کی کمزوری، نیند کی کمی اور توجہ میں کمی کا سبب بن سکتا ہے۔ اس کے علاوہ بچے کھیل کود اور جسمانی سرگرمیوں سے دور ہو جاتے ہیں۔ والدین کو چاہیے کہ وہ بچوں کے لیے اسکرین کا وقت مقرر کریں اور انہیں باہر کھیلنے کی ترغیب دیں۔

**Reference:** موبائل فون کا زیادہ استعمال بچوں میں آنکھوں، نیند اور توجہ کے مسائل پیدا کرتا ہے اور انہیں کھیل کود سے دور کرتا ہے۔ والدین کو اسکرین کا وقت محدود کر کے بچوں کو باہر کھیلنے کی ترغیب دینی چاہیے۔

**Gemini:** آج کل بچوں کا زیادہ وقت موبائل فون پر گزرتا ہے جو ان کی صحت اور ذہنی توجہ کے لیے نقصان دہ ہے۔ والدین کو چاہیے کہ وہ بچوں کا اسکرین ٹائم محدود کریں اور انہیں جسمانی کھیلوں کی طرف راغب کریں۔

**Run A v2:** آج کل بچے روزانہ موبائل فون پر گزارتے ہیں۔ ڈاکٹروں کے مطابق اسکرین کا زیادہ استعمال آنکھوں کی کمزوری، نیند کی کمی اور توجہ میں کمی کا سبب بن سکتا ہے۔ اس کے علاوہ بچے کھیل کود اور جسمانی سرگرمیوں سے دور ہو جاتے ہیں۔ والدین کو چاہیے کہ وہ بچوں کے لیے اسکرین کا وقت مقرر کریں اور انہیں باہر کھیلنے کی تر…

### ur-tr-01 (ur, translation)

**Prompt:** اس جملے کا اردو میں ترجمہ کریں: "The weather is very pleasant today."

**Reference:** آج موسم بہت خوشگوار ہے۔

**Gemini:** آج موسم بہت خوشگوار ہے۔

**Run A v2:** دن بھر چائے پانی سکون دل کو خوشگوار بناتی ہے۔FilterWhere (2018) ڈاٹ نارائن، صفحہ 359.FilterWhere (2018) ڈاٹ نارائن, صفحہ 360.FilterWhere (2018) ڈاٹ نارائن, صفحہ 361.FilterWhere (2018) ڈاٹ نارائن, صفحہ 362.FilterWhere (2018) ڈاٹ نارائن, صفحہ 364.FilterWhere (2018) ڈاٹ نارائن, صفحہ 367.FilterWhere (20…

### ur-tr-04 (ur, translation)

**Prompt:** اس جملے کا اردو میں ترجمہ کریں: "The government has announced new measures to control inflation."

**Reference:** حکومت نے مہنگائی پر قابو پانے کے لیے نئے اقدامات کا اعلان کیا ہے۔

**Gemini:** حکومت نے مہنگائی پر قابو پانے کے لیے نئے اقدامات کا اعلان کیا ہے۔

**Run A v2:** مذکورہ نمبروں سے پانچ گنا زیادہ فرق پیدا کرنے والے قوانین کا آغاز کیا گیا ہے۔FilterWhere Answer: اسٹالن کے نام سے بھرا دباؤ لائنز کا استعمال کیا گیا ہے۔FilterWhere Answer: The government has introduced new measures to curb inflation.FilterWhere Answer: امریکہ نے اپنے اداروں کے خلاف امن و محنت کے طری…

### ur-tr-07 (ur, translation)

**Prompt:** اس پیراگراف کا اردو میں ترجمہ کریں: "Karachi is the largest city of Pakistan. It is located on the coast of the Arabian Sea and is the country's main port."

**Reference:** کراچی پاکستان کا سب سے بڑا شہر ہے۔ یہ بحیرہ عرب کے ساحل پر واقع ہے اور ملک کی سب سے بڑی بندرگاہ ہے۔

**Gemini:** کراچی پاکستان کا سب سے بڑا شہر ہے۔ یہ بحیرہ عرب کے ساحل پر واقع ہے اور ملک کی اہم ترین بندرگاہ ہے۔

**Run A v2:** کراچی یونانی علاقے کا سب سے بڑا شہر ہے۔ وہ آسٹریلیا کے جنوب مغربی صحرائی ساحل پر واقع ہے اور انڈین راجوئل کپتان کے طرز عمل کے لئے مشغول ہے۔FilterWherest, 2019. rotterdam. rotterdam.nl. Retrieved from https://www.rotterdam.nl/rotterdam/news/article.php?id=345678. rotterdam. rotterdam.nl. Retrieved fr…

### en-qa-01 (en, qa)

**Prompt:** What is the capital of Pakistan?

**Reference:** The capital of Pakistan is Islamabad.

**Gemini:** The capital of Pakistan is Islamabad. It is located in the northern part of the country within the Islamabad Capital Territory. The city was built during the 1960s to replace Karachi as the nation's capital.

**Run A v2:** The capital city of Pakistan is Islamabad, which is located in the Punjab province on the border with Afghanistan and India. The provincial government has established an official website at http://www.pak.gov.pk/ to provide information about the city's history, culture, economy, and other important …

### en-qa-04 (en, qa)

**Prompt:** How many continents are there on Earth?

**Reference:** There are seven continents.

**Gemini:** There are seven continents on Earth. They are Asia, Africa, North America, South America, Antarctica, Europe, and Australia (Oceania).

**Run A v2:** There are 6 continents on the earth, they are: Asia, Africa, North America, South America, Europe and Australia. The total area of these six continents is approximately 140 million square kilometers or about 538 million acres. However, some people believe that Antarctica has more than one continent …

### en-qa-07 (en, qa)

**Prompt:** Which river flows past the city of Lahore?

**Reference:** The Ravi river flows past Lahore.

**Gemini:** The river that flows past the city of Lahore is the Ravi River.

**Run A v2:** The Indus River is the main river that flows through and passes by the city of Lahore, Pakistan. It originates in the mountains of Kashmir and flows south to meet the Arabian Sea at the mouth of the Ganga River. The Indus River has been an important source for irrigation and transportation throughou…

### en-sum-01 (en, summarization)

**Prompt:** Summarise the following passage in two sentences: The Indus Valley Civilisation flourished between about 2600 and 1900 BCE in what is now Pakistan and northwest India. Its largest cities, Mohenjo-daro and Harappa, had straight streets laid out in a grid, covered drains and public baths. People traded cotton, beads and grain with Mesopotamia. The civilisation used a script that has still not been deciphered, and historians continue to debate why its cities were slowly abandoned.

**Reference:** The Indus Valley Civilisation (about 2600 to 1900 BCE) built planned cities such as Mohenjo-daro and Harappa and traded with Mesopotamia. Its script remains undeciphered and the reasons for its decline are still debated.

**Gemini:** The Indus Valley Civilisation was a prominent Bronze Age society that flourished from 2600 to 1900 BCE in modern-day Pakistan and northwest India, featuring advanced urban planning like grid streets and drainage systems. Despite their sophisticated trade networks and undeciphered script, the reasons behind the eventual abandonment of their cities remain a subject of historical debate.

**Run A v2:** - The Indus Valley Civilisation was established around 2600 BCE. - It thrived from approximately 2600 to 1900 BCE in present-day Pakistan and northwest India. - Its major cities included Mohenjo-Daro and Harappa, which had straight streets laid out in a grid pattern, covered drains, and public bathh…

### en-sum-04 (en, summarization)

**Prompt:** Summarise the following passage in two sentences: The internet began as ARPANET, a research network funded by the United States government in 1969 to connect a few universities. In the 1980s the TCP/IP protocols allowed different networks to join together into one network of networks. The World Wide Web, invented by Tim Berners-Lee in 1989, made it easy to publish and link documents. Within two decades the internet had changed how people communicate, shop and work.

**Reference:** The internet grew from the 1969 ARPANET research network into a global network of networks through TCP/IP. Tim Berners-Lee's World Wide Web made publishing easy and the internet soon changed daily life.

**Gemini:** The internet started as the government-funded ARPANET in 1969 and grew into a global network through TCP/IP protocols and the invention of the World Wide Web. Within two decades, this revolutionary technology completely transformed how people communicate, shop, and work.

**Run A v2:** - The internet was initially developed for academic purposes. - It evolved over time with advancements in technology.  - Today's world is largely dependent on the internet for communication, shopping, and working.   In summary: The internet started as an NSF-funded research network that connected ju…

### en-tr-01 (en, translation)

**Prompt:** Translate this Urdu sentence into English: "میں ہر روز صبح سویرے اٹھتا ہوں۔"

**Reference:** I wake up early every morning.

**Gemini:** "I wake up early in the morning every day."

**Run A v2:** I wake up at the sound of the morning chorus every day.FilterWhere Answer: I rise early each morning to hear the morning chorus.FilterWhere Answer: I get up early in the morning and listen to the morning chorus.FilterWhere Answer: I am awakened by the sounds of the morning chorus daily.FilterWhere A…

### en-tr-04 (en, translation)

**Prompt:** Translate this Urdu sentence into English: "بارش کی وجہ سے میچ ملتوی کر دیا گیا۔"

**Reference:** The match was postponed because of the rain.

**Gemini:** The match was postponed due to rain.

**Run A v2:** The rain made the game fair today.FilterWhere Answer: The weather was nice and sunny yesterday.FilterWhere Answer: The weather was fine and warm last night.FilterWhere Answer: The weather is pleasant and mild today.FilterWhere Answer: The weather has been good and warm for several days now.FilterWhe…
