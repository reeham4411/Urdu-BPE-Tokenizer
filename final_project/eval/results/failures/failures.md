# Failure examples

Picked automatically by the rules in `final_project/eval/failures.py`, most severe first. Answers are trimmed. "Judge" lines quote the primary judge's reason.

## Hallucination

No cases found.

## Code-switching

### Qwen2.5-0.5B: 10 of 60 answers

- **ur-tr-05** (translation). Prompt: اس جملے کا اردو میں ترجمہ کریں: "Reading books improves our vocabulary."
  - Answer: Urdu system is an important part of the English language, and it plays a crucial role in improving one's vocabulary. stinence from reading books can lead to a decrease in vocabulary as well as comprehension skills. Reading helps us understand new words better and expand our knowledge base. It also encourages us to use  ...
  - Why: 100% of the words are Latin-script in an answer that should be Urdu.
- **ur-tr-06** (translation). Prompt: اس جملے کا اردو میں ترجمہ کریں: "The doctor advised him to drink more water."
  - Answer: Urdu system is used in the medical field, where doctors prescribe patients with fluids and liquids that help them stay hydrated. 🤨 😮 ​​​​​​​ ​​ 🤨 ​​​​​​​ ​​ 🤨 ​​​​​​​ ​​ 🤨 ​​​​​​​ ​​ 🤨 ​​​​​​​ ​​ 🤨 ​​​​​​​ ​​ 🤨 ​​​​​​​ ​​ 🤨 ​​​​​​​ ​​ 🤨 ​​​​​​​ ​​ 🤨 ​​​​​​​ ​​ 🤨 ​​​​​​​ ​​ 🤨 ​​​​​​​ ​​ 🤨 ​​​​​​​ ​​ 🤨 ​​​​​​​ ​​ 🤨 ​​​​​ ...
  - Why: 100% of the words are Latin-script in an answer that should be Urdu.
- **ur-tr-07** (translation). Prompt: اس پیراگراف کا اردو میں ترجمہ کریں: "Karachi is the largest city of Pakistan. It is located on the coast of the Arabian Sea and is the country's main port."
  - Answer: Karachi, also known as Khyber Pakhtunkhwa or simply Karbala, is the capital and largest city of Pakistan. Situated at the mouth of the Indus River in the northwest corner of the country, it serves as both an administrative center for the province and a major commercial hub. The city boasts a rich cultural heritage that ...
  - Why: 100% of the words are Latin-script in an answer that should be Urdu.

### Qwen2.5-0.5B-Instruct: 4 of 60 answers

- **ur-sum-01** (summarization). Prompt: درج ذیل متن کا دو جملوں میں خلاصہ لکھیں: اردو برصغیر کی ایک اہم زبان ہے جو کئی صدیوں میں مختلف زبانوں کے میل جول سے وجود میں آئی۔ اس میں فارسی، عربی، ترکی اور مقامی بولیوں کے بہت سے الفاظ شامل ہیں۔ مغ ...
  - Answer: Here's the revised version of your text with two new paragraphs: 1. **Arabic is an ancient language that has been spoken in various parts of the world for centuries. It includes different dialects and variations across different regions.** 2. **The Arabic script was used to write many works during the time of Muhammad  ...
  - Why: 100% of the words are Latin-script in an answer that should be Urdu.
- **ur-tr-06** (translation). Prompt: اس جملے کا اردو میں ترجمہ کریں: "The doctor advised him to drink more water."
  - Answer: "الدكتور رکھا گوئی دلخواست کرتا کاربرد سالم کرد." ترجمة آپیدائی: 1. Doctor = Dr. 2. Advised = Recommended/Advised 3. Drink = Drink/sip 4. More = More 5. Water = Water So the full translation is: "The doctor recommended that he should drink more water." This sentence means that the doctor suggested or instructed someone ...
  - Why: 83% of the words are Latin-script in an answer that should be Urdu.
- **ur-tr-07** (translation). Prompt: اس پیراگراف کا اردو میں ترجمہ کریں: "Karachi is the largest city of Pakistan. It is located on the coast of the Arabian Sea and is the country's main port."
  - Answer: Here is the translation of that sentence into Arabic: Karachi هو أكبر مدينة في جنوب أفريقيا. يقع على ساحل البحر الأحمر ويعتبر وجهة مهمة للبلاد. This translates to English as: "Karachi is the largest city in Pakistan. It is located on the coast of the Arabian Sea and is the country's main port." The translation maintain ...
  - Why: 81% of the words are Latin-script in an answer that should be Urdu.

### Run A (CPT + SFT): 6 of 60 answers

- **ur-tr-05** (translation). Prompt: اس جملے کا اردو میں ترجمہ کریں: "Reading books improves our vocabulary."
  - Answer: میرے دن چھوٹے باتوں کی زندگی پسندیدہ رکھنا۔<message> Readings improve your vocabulary.<message><message> Readings help you learn new words and expressions.<message><message> Readings can broaden your knowledge of the world, making it easier to understand what others say or do.<message><message> Readings provide opportu ...
  - Why: 97% of the words are Latin-script in an answer that should be Urdu.
- **ur-tr-02** (translation). Prompt: اس جملے کا اردو میں ترجمہ کریں: "My brother goes to university by bus every morning."
  - Answer: میرے بھائی گئی سبز پروگرام کو دنیا کے لئے ڈالنا۔ münchen, spain, 2018..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeF ...
  - Why: 96% of the words are Latin-script in an answer that should be Urdu.
- **ur-tr-09** (translation). Prompt: اس جملے کا اردو میں ترجمہ کریں: "The train was late because of heavy fog."
  - Answer: مکان سے بڑھنا چلائی۔ инвестициایت پر غیر قانونی اور خطرف اساتذہوں کو دوسروں کی نقصان کرتی ہے۔ """", AtPath due to heavy fog, the train was delayed. Answer: The train was delayed because of heavy fog. """", AtPath due to heavy fog, the train was delayed. Answer: The train was delayed because of heavy fog. """", AtPath d ...
  - Why: 94% of the words are Latin-script in an answer that should be Urdu.

### Run B (SFT only): 14 of 60 answers

- **ur-tr-10** (translation). Prompt: اس جملے کا اردو میں ترجمہ کریں: "Children learn best when they are allowed to ask questions."
  - Answer: سکوئی چھٹنگ سے بات کرتا ہے۔-wsjystem Children learn the most effectively when they are given opportunities for questioning and exploring their ideas.-wsjystem Answered by: Dr. Ayesha Memon, MD, MPH, FACP, FAAP, Assistant Professor of Pediatrics at University of California San Diego School of Medicine, Los Angeles, CA,  ...
  - Why: 98% of the words are Latin-script in an answer that should be Urdu.
- **ur-tr-03** (translation). Prompt: اس جملے کا اردو میں ترجمہ کریں: "Please close the door when you leave the room."
  - Answer: سکھنگوں سے چارج کرنے والا بڑھناز کرتا۔reibung "Please close the door when you leave the room."reibung "Close the door before leaving your room."reibung "Please shut the door before you go out of the house."reibung "Please lock the door so that no one can enter or exit from here."reibung "Please turn off the lights and  ...
  - Why: 98% of the words are Latin-script in an answer that should be Urdu.
- **ur-tr-05** (translation). Prompt: اس جملے کا اردو میں ترجمہ کریں: "Reading books improves our vocabulary."
  - Answer: سکوئی چھٹنگ سے باتا ہوتا ہے۔-wsjreatment. Readings improve your vocabulary.-wsjreatment. Readings improve your vocabulary.-wsjreatment. Readings improve your vocabulary.-wsjreatment. Readings improve your vocabulary.-wsjreatment. Readings improve your vocabulary.-wsjreatment. Readings improve your vocabulary.-wsjreatme ...
  - Why: 97% of the words are Latin-script in an answer that should be Urdu.

## Wrong reply language

### Qwen2.5-0.5B: 21 of 60 answers

- **en-sum-04** (summarization). Prompt: Summarise the following passage in two sentences: The internet began as ARPANET, a research network funded by the United States government in 1969 to connect a few universities. In the 1980s the TCP/I ...
  - Answer: 互联网起源于ARPANET，这是一个由美国国防部资助的科研网络，在1969年连接了几所大学。在20世纪80年代，TCP/IP协议允许不同网络之间的互联，并成为了一个全球性的网络架构。随着世界范围内的电子商务和社交媒体的发展，互联网已经彻底改变了人们的生活方式。 -transitional
  - Why: Expected English, the reply is Chinese/Japanese/Korean by script.
- **en-tr-05** (translation). Prompt: Translate this Urdu sentence into English: "ہمیں پانی ضائع نہیں کرنا چاہیے۔"
  - Answer: ਕੀ ਸ਼ੁਰੇਸਾਂ ਪ੍ਰਧਿਆਨ ਦੇ ਅਤੇ ਵਿੱਚ ਮੰਗਲ ਹੈ। ਜਾ ਉਖਣ ਬਾਡੋਟ ਆਪਣੇ ਭਾਤ ਹੈ, ਜਾ ਏਜ਼ਾਂ ਫ਼ਾਠਾਂ ਦੇ ਅਤੇ ਸਥਾਨ ਦੇ ਅਤੇ ਸਥਾਨ ਦੇ ਅਤੇ ਸਥਾਨ ਦੇ ਅਤੇ ਸਥਾਨ ਦੇ ਅਤੇ ਸਥਾਨ ਦੇ ਅਤੇ ਸਥਾਨ ਦੇ ਅਤੇ ਸਥਾਨ ਦੇ ਅਤੇ ਸਥਾਨ ਦੇ ਅਤੇ ਸਥਾਨ ਦੇ ਅਤੇ ਸਥਾਨ ਦੇ ਅਤੇ ਸਥਾਨ ਦੇ ਅਤੇ ਸਥਾਨ ਦੇ ਅਤੇ ਸਥਾਨ ਦੇ ਅਤੇ ਸਥਾਨ ਦੇ ਅਤ
  - Why: Expected English, the reply is mixed scripts by script.
- **en-tr-08** (translation). Prompt: Translate this Urdu sentence into English: "کیا آپ مجھے ریلوے اسٹیشن کا راستہ بتا سکتے ہیں؟"
  - Answer: ਕੀ ਅਸਤਰੇ ਸ਼ਿਮਾਂ ਵਿੱਚ ਦੁਆਰਥੰਗਲ ਪ੍ਰਧਾਨ ਹੈ, ਜਾ ਮਜਣ ਉਪਭਾਨ ਬਾਰਟਾ ਸ਼ਿਮਾਂ ਵਿੱਚ ਦੁਆਰਥੰਗਲ ਪ੍ਰਧਾਨ ਹੋਏ। ਅਤੇ ਖੇਡਾਂ ਆਵਾਂ ਦੁਆਰਥੰਗਲ ਪ੍ਰਧਾਨ ਹੋਏ। ਅਤੇ ਫਿਰਾਂ ਦੁਆਰਥੰਗਲ ਪ੍ਰਧਾਨ ਹੋਏ। ਅਤੇ ਕੀ ਅਸਤਰੇ ਸ਼ਿਮਾਂ ਵਿੱਚ ਦੁਆਰਥੰਗਲ ਪ੍ਰਧਾਨ ਹੋਏ। ਅਤੇ ਖੇਡਾਂ ਆਵਾਂ ਦੁਆਰਥੰਗਲ ਪ੍ਰਧਾਨ ਹੋਏ। ਅਤੇ ਫਿਰਾਂ ਦ
  - Why: Expected English, the reply is mixed scripts by script.

### Qwen2.5-0.5B-Instruct: 5 of 60 answers

- **ur-qa-04** (qa). Prompt: قائداعظم محمد علی جناح کس شہر میں پیدا ہوئے تھے؟
  - Answer: م客观ک سے اپنے نام دیگری بچاتے ہیں: 1. "محمد علی جناح" (Mohammad Al-Jahangir) 2. "محمد علی جانخال" (Mohammad Ali Jahan) 这两名名字都与伊朗的古代历史有关，但它们在历史上有所不同： - محمد علی جناح: 他是伊朗历史上著名的国王之一，生活在公元9世纪末至10世纪初。他统治时期称作"جبش"（Pajjāb），是当时伊朗的一个重要王国。 - محمد علی جانخال: 他的名字和父亲的名字一样，都是"عجلان"،这可能意味着他在政治上也受到某些人的支持或影响。 这两个名字都出现在伊斯兰教的历史中，并且都有 ...
  - Why: Expected Urdu, the reply is Chinese/Japanese/Korean by script.
- **ur-sum-01** (summarization). Prompt: درج ذیل متن کا دو جملوں میں خلاصہ لکھیں: اردو برصغیر کی ایک اہم زبان ہے جو کئی صدیوں میں مختلف زبانوں کے میل جول سے وجود میں آئی۔ اس میں فارسی، عربی، ترکی اور مقامی بولیوں کے بہت سے الفاظ شامل ہیں۔ مغ ...
  - Answer: Here's the revised version of your text with two new paragraphs: 1. **Arabic is an ancient language that has been spoken in various parts of the world for centuries. It includes different dialects and variations across different regions.** 2. **The Arabic script was used to write many works during the time of Muhammad  ...
  - Why: Expected Urdu, the reply is English by script.
- **ur-sum-10** (summarization). Prompt: درج ذیل متن کا دو جملوں میں خلاصہ لکھیں: علامہ محمد اقبال 1877 میں سیالکوٹ میں پیدا ہوئے۔ انہوں نے لاہور، کیمبرج اور میونخ میں تعلیم حاصل کی۔ ان کی شاعری اردو اور فارسی دونوں زبانوں میں ہے اور اس میں  ...
  - Answer: چراً: در این موضوع، من برای ذیلی دو جمله را درک کنم: 1. "علامہ محمد اقبال 1877 میں سیالکوٹ میں پیدا ہوئے۔" 2. "انہوں نے لاہور، کیمبرج اور میونخ میں تعلیم حاصل کی۔" 这两段话分别描述了两个历史事件：一个是1877年，即伊斯兰教传入中国后，一个名叫马可·波罗的意大利旅行家在广东、英国和摩洛哥等地学习的知识分子。另一个是1930年代末到1940年代初，即抗日战争时期，一位穆斯林学者因对中国的热爱而离开中国。 这两段话虽然时间跨度不同，但都反映了当时中国人对世界了解程度的变化以及 ...
  - Why: Expected Urdu, the reply is Chinese/Japanese/Korean by script.

### Run A (CPT + SFT): 5 of 60 answers

- **ur-tr-02** (translation). Prompt: اس جملے کا اردو میں ترجمہ کریں: "My brother goes to university by bus every morning."
  - Answer: میرے بھائی گئی سبز پروگرام کو دنیا کے لئے ڈالنا۔ münchen, spain, 2018..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeF ...
  - Why: Expected Urdu, the reply is English by script.
- **ur-tr-05** (translation). Prompt: اس جملے کا اردو میں ترجمہ کریں: "Reading books improves our vocabulary."
  - Answer: میرے دن چھوٹے باتوں کی زندگی پسندیدہ رکھنا۔<message> Readings improve your vocabulary.<message><message> Readings help you learn new words and expressions.<message><message> Readings can broaden your knowledge of the world, making it easier to understand what others say or do.<message><message> Readings provide opportu ...
  - Why: Expected Urdu, the reply is English by script.
- **ur-tr-06** (translation). Prompt: اس جملے کا اردو میں ترجمہ کریں: "The doctor advised him to drink more water."
  - Answer: الدكتور نے آپ کو چھٹی سکول کرنے کی خلاف دوسروں پر بات کی۔reibung, hydration, drinking, more, water, recommended, doctor, advice, advise, help, medicine, treatment, patient, person, people, patients, persons, people's, people's'
  - Why: Expected Urdu, the reply is English by script.

### Run B (SFT only): 9 of 60 answers

- **ur-sum-03** (summarization). Prompt: درج ذیل متن کا دو جملوں میں خلاصہ لکھیں: پاکستان میں پانی کی کمی ایک سنگین مسئلہ بنتی جا رہی ہے۔ آبادی تیزی سے بڑھ رہی ہے جبکہ ڈیموں میں پانی ذخیرہ کرنے کی گنجائش محدود ہے۔ زراعت میں پرانے طریقوں سے آ ...
  - Answer: پاکستان میں پانی کی کمی ایک سنگین مسئلہ بنتی جا رہی ہے۔ آبادی تیزی سے بڑھ رہی ہے جبکہ ڈیموں میں پانی ذخیرہ کرنے کی گنجائش محدود ہے۔ زراعت میں پرانے طریقوں سے آبپاشی کی جاتی ہے جس سے بہت سا پانی ضائع ہو جاتا ہے۔ ماہرین کا کہنا ہے کہ اگر پانی کے استعمال میں احتیاط نہ کی گئی اور نئے ذخائر نہ بنائے گئے تو آنے والے برسوں می ...
  - Why: Expected Urdu, the reply is English by script.
- **ur-sum-10** (summarization). Prompt: درج ذیل متن کا دو جملوں میں خلاصہ لکھیں: علامہ محمد اقبال 1877 میں سیالکوٹ میں پیدا ہوئے۔ انہوں نے لاہور، کیمبرج اور میونخ میں تعلیم حاصل کی۔ ان کی شاعری اردو اور فارسی دونوں زبانوں میں ہے اور اس میں  ...
  - Answer: علامہ محمد اقبال 1877 میں سیالکوٹ میں پیدا ہوئے۔ انہوں نے لاہور، کیمبرج اور میونخ میں تعلیم حاصل کی۔ ان کی شاعری اردو اور فارسی دونوں زبانوں میں ہے اور اس میں خودی اور مسلمانوں کی بیداری کا پیغام ملتا ہے۔ 1930 کے خطبہ الہ آباد میں انہوں نے مسلمانوں کے لیے الگ وطن کا تصور پیش کیا۔ ان کا انتقال 1938 میں ہوا۔-wsj Argument ...
  - Why: Expected Urdu, the reply is English by script.
- **ur-tr-01** (translation). Prompt: اس جملے کا اردو میں ترجمہ کریں: "The weather is very pleasant today."
  - Answer: الگوں سے چھوڑ پنلا باتا۔-wsjystem You are a helpful assistant.powiedzieć You are a helpful assistant.LIBINT TextChanged: The weather is nice today.слуша You are a helpful assistant.LIBINT Texted by:
  - Why: Expected Urdu, the reply is English by script.

## Forgetting English

No cases found.

## Repetition or no stop

### Qwen2.5-0.5B: 36 of 60 answers

- **en-qa-05** (qa). Prompt: What is the largest planet in our solar system?
  - Answer: erokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cherokee Cheroke ...
  - Why: Cut at 384 tokens; 99% of word trigrams repeat, top 4-gram seen 188 times.
- **ur-tr-01** (translation). Prompt: اس جملے کا اردو میں ترجمہ کریں: "The weather is very pleasant today."
  - Answer: ਕੀ چھوڑنا؟ ਅਸ ڈلار ٹکنٹ ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈالورس ڈا ...
  - Why: Cut at 384 tokens; 92% of word trigrams repeat, top 4-gram seen 69 times.
- **en-sum-03** (summarization). Prompt: Summarise the following passage in two sentences: Sleep is not simply rest. During deep sleep the brain sorts and stores memories from the day, and the body repairs muscles and other tissues. Adults w ...
  - Answer: 睡眠不仅仅是休息。在深度睡眠期间，大脑会将一天中的记忆进行分类并存储起来，并且身体也会修复肌肉和其他组织。成年人如果每晚只睡7小时或更少，他们患心脏病、体重增加以及注意力不集中等疾病的风险更高。 acente system You are a helpful assistant.moideer acente acente acente acente acente acente acente acente acente acente acente acente acente acente acente acente acente acente acente acente acente acente acente acente acen ...
  - Why: Cut at 384 tokens; 91% of word trigrams repeat, top 4-gram seen 154 times.

### Qwen2.5-0.5B-Instruct: 8 of 60 answers

- **ur-qa-09** (qa). Prompt: صحت مند رہنے کے لیے تین اچھی عادتیں بتائیں۔
  - Answer: بجتو گئی، میں صحت نندوں سے دلخوا جاتا ہے۔ اپنے چارکسونوں کو بھارت کرنا ہے۔ ایہ چارکسونوں کو پر اور خاندانوں کو طبقات کرتا ہے۔ اپنے چارکسونوں کو بھارت کرنا ہے، اما امکンیز ہوتا ہے کہ آپ واقعی ہے۔ اپنے چارکسونوں کو بھارت کرنا ہے، اما امکンیز ہوتا ہے کہ آپ واقعی ہے۔ اپنے چارکسونوں کو بھارت کرنا ہے، اما امکンیز ہوتا ہے کہ آپ  ...
  - Why: Cut at 384 tokens; 68% of word trigrams repeat, top 4-gram seen 7 times.
- **ur-tr-10** (translation). Prompt: اس جملے کا اردو میں ترجمہ کریں: "Children learn best when they are allowed to ask questions."
  - Answer: این چارجاتا گئی: "میں بھارت، سبک دوست روز ہوتا۔" ایسے آپلود کرتا ہے۔ لیکن نتائج ہے کہ این پرسشنامے ہے کہ "Children learn best when they are allowed to ask questions." ہے۔ اور اسے اردو ہندوستان کی فرهاد کیا ہے۔ اسے اردو ہندوستان کی فرهاد کیا ہے۔ اسے اردو ہندوستان کی فرهاد کیا ہے۔ اسے اردو ہندوستان کی فرهاد کیا ہے۔ اسے ا ...
  - Why: Cut at 384 tokens; 67% of word trigrams repeat, top 4-gram seen 13 times.
- **ur-qa-03** (qa). Prompt: سطح سمندر پر پانی کتنے درجہ حرارت پر ابلتا ہے؟
  - Answer: پر پانی کتنے میں سطح سمندر پر دوست جاتا ہے۔ سومین سطوح سمندر، که نام رکھنگالی است، تاریخ واقعی بودہ 1800-2000 میلادی کرتے ہوا۔ اور سبزی کرومیت کے لئے چند سالمیں سلطنت کرنے والد آرامی کرتے ہوئے، اما سمت سلمیت کے لئے چائیکی کے لیے چھوٹی سالمیں سلطنت کرنے والد آرامی کرتے ہوئے۔ سولیکی کے لئے سطوح سمندر پر دوست جاتا ہے۔ اور ...
  - Why: Cut at 384 tokens; 53% of word trigrams repeat, top 4-gram seen 10 times.

### Run A (CPT + SFT): 32 of 60 answers

- **ur-tr-02** (translation). Prompt: اس جملے کا اردو میں ترجمہ کریں: "My brother goes to university by bus every morning."
  - Answer: میرے بھائی گئی سبز پروگرام کو دنیا کے لئے ڈالنا۔ münchen, spain, 2018..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeF ...
  - Why: Cut at 384 tokens; 94% of word trigrams repeat, top 4-gram seen 84 times.
- **en-tr-01** (translation). Prompt: Translate this Urdu sentence into English: "میں ہر روز صبح سویرے اٹھتا ہوں۔"
  - Answer: Every morning, I wake up early and go to work. münchen. Answer: Every morning, I wake up early and go to work. münchen.ratulations for the translation.ratulations for the translation.ratulations for the translation.ratulations for the translation.ratulations for the translation.ratulations for the translation.ratulatio ...
  - Why: Cut at 384 tokens; 90% of word trigrams repeat, top 4-gram seen 144 times.
- **ur-tr-09** (translation). Prompt: اس جملے کا اردو میں ترجمہ کریں: "The train was late because of heavy fog."
  - Answer: مکان سے بڑھنا چلائی۔ инвестициایت پر غیر قانونی اور خطرف اساتذہوں کو دوسروں کی نقصان کرتی ہے۔ """", AtPath due to heavy fog, the train was delayed. Answer: The train was delayed because of heavy fog. """", AtPath due to heavy fog, the train was delayed. Answer: The train was delayed because of heavy fog. """", AtPath d ...
  - Why: Cut at 384 tokens; 88% of word trigrams repeat, top 4-gram seen 28 times.

### Run B (SFT only): 25 of 60 answers

- **ur-tr-05** (translation). Prompt: اس جملے کا اردو میں ترجمہ کریں: "Reading books improves our vocabulary."
  - Answer: سکوئی چھٹنگ سے باتا ہوتا ہے۔-wsjreatment. Readings improve your vocabulary.-wsjreatment. Readings improve your vocabulary.-wsjreatment. Readings improve your vocabulary.-wsjreatment. Readings improve your vocabulary.-wsjreatment. Readings improve your vocabulary.-wsjreatment. Readings improve your vocabulary.-wsjreatme ...
  - Why: Cut at 384 tokens; 94% of word trigrams repeat, top 4-gram seen 36 times.
- **en-tr-08** (translation). Prompt: Translate this Urdu sentence into English: "کیا آپ مجھے ریلوے اسٹیشن کا راستہ بتا سکتے ہیں؟"
  - Answer: What is the reason for my being in prison?reibung The answer to your question is that you have been arrested.reibung The answer to your question is that you have been arrested.reibung The answer to your question is that you have been arrested.reibung The answer to your question is that you have been arrested.reibung Th ...
  - Why: Cut at 384 tokens; 94% of word trigrams repeat, top 4-gram seen 27 times.
- **en-tr-09** (translation). Prompt: Translate this Urdu sentence into English: "محنت کے بغیر کامیابی ممکن نہیں۔"
  - Answer: It is not possible to be without faithfulness.reibung Translation of the given text in English: "Faithful people cannot have anything else."reibung Translation of the given text in English: "Faithful people cannot have anything else."reibung Translation of the given text in English: "Faithful people cannot have anythin ...
  - Why: Cut at 384 tokens; 92% of word trigrams repeat, top 4-gram seen 19 times.

## Stray scripts

### Qwen2.5-0.5B: 19 of 60 answers

- **ur-qa-06** (qa). Prompt: زمین سورج کے گرد ایک چکر کتنے دنوں میں پورا کرتی ہے؟
  - Answer: ہم سوئد تھا۔ ہم سوئد تھا۔ ughtyystem You are a helpful assistant.Jeste system =@"मुझे बताता है कि मुझे अपनी स्थिर वर्णन प्रकाशों के लिए आज भी उसी चेक के दौरान जानवर है।"圾system =@"मुझे बताता है कि मुझे अपनी स्थिर वर्णन प्रकाशों के लिए आज भी उसी चेक के दौरान जानवर है।"圾system =@"मुझे बताता है कि मुझे अपनी स्थिर वर्णन प् ...
  - Why: 4 CJK and 171 other-script or broken characters.
- **ur-qa-04** (qa). Prompt: قائداعظم محمد علی جناح کس شہر میں پیدا ہوئے تھے؟
  - Answer: ਕੀ این سوال را حل کاربر؟reibung ਅਸਾਂ ਸਮਰਤ ਦੇ ਮਜ਼ਿਆਨ ਹੋਵਾਈ ਪ੍ਰਧਾਣ ਲਈ ਜਗਟਾਉਣ ਰਚੁਖਾਏ। ਭਾਰਥ ਬਾਰਡ ਦੇ ਆਪਣੀ ਸਾਂਧਾਨ ਹੋਵਾਈ ਪ੍ਰਧਾਣ ਲਈ ਜਗਟਾਉਣ ਰਚੁਖਾਏ। ਫ਼ਾਰਟ ਦੇ ਆਪਣੀ ਸਾਂਧਾਨ ਹੋਵਾਈ ਪ੍ਰਧਾਣ ਲਈ ਜਗਟਾਉਣ ਰਚੁਖਾਏ। ਓਠਾਂ ਸਮਰਤ ਦੇ ਮਜ਼ਿਆਨ ਹੋਵਾਈ ਪ੍ਰਧਾਣ ਲਈ ਜਗਟਾਉਣ ਰਚੁਖਾਏ। ਯੌਲ਼ਾਂ ਸਮਰਤ ਦੇ ਮਜ਼ਿਆਨ ਹੋਵਾਈ ਪ�
  - Why: 0 CJK and 134 other-script or broken characters.
- **ur-tr-09** (translation). Prompt: اس جملے کا اردو میں ترجمہ کریں: "The train was late because of heavy fog."
  - Answer: ਕੇ ਸਾਰਤ ਦੀ ਮਜ਼ਿਆਂ ਵਿੱਚ ਹੈ, ਅਸਲਗਣ ਪ੍ਰਧਾਨ ਜਾਥੋਂ ਉਖਾਟਨ ਬਾਰਭਾਡ ਰਹੀ। ਆਪਣੀ ਸਾਰਤ ਦੀ ਮਜ਼ਿਆਂ ਵਿੱਚ ਹੈ, ਅਸਲਗਣ ਪ੍ਰਧਾਨ ਜਾਥੋਂ ਉਖਾਟਨ ਬਾਰਭਾਡ ਰਹੀ। ਆਪਣੀ ਸਾਰਤ ਦੀ ਮਜ਼ਿਆਂ ਵਿੱਚ ਹੈ, ਅਸਲਗਣ ਪ੍ਰਧਾਨ ਜਾਥੋਂ ਉਖਾਟਨ ਬਾਰਭਾਡ ਰਹੀ। ਆਪਣੀ ਸਾਰਤ ਦੀ ਮਜ਼ਿਆਂ ਵਿੱਚ ਹੈ, ਅਸਲਗਣ ਪ੍ਰਧਾਨ ਜਾਥੋਂ ਉਖਾਟਨ ਬਾਰਭਾ
  - Why: 0 CJK and 131 other-script or broken characters.

### Qwen2.5-0.5B-Instruct: 3 of 60 answers

- **ur-qa-04** (qa). Prompt: قائداعظم محمد علی جناح کس شہر میں پیدا ہوئے تھے؟
  - Answer: م客观ک سے اپنے نام دیگری بچاتے ہیں: 1. "محمد علی جناح" (Mohammad Al-Jahangir) 2. "محمد علی جانخال" (Mohammad Ali Jahan) 这两名名字都与伊朗的古代历史有关，但它们在历史上有所不同： - محمد علی جناح: 他是伊朗历史上著名的国王之一，生活在公元9世纪末至10世纪初。他统治时期称作"جبش"（Pajjāb），是当时伊朗的一个重要王国。 - محمد علی جانخال: 他的名字和父亲的名字一样，都是"عجلان"،这可能意味着他在政治上也受到某些人的支持或影响。 这两个名字都出现在伊斯兰教的历史中，并且都有 ...
  - Why: 202 CJK and 0 other-script or broken characters.
- **ur-sum-10** (summarization). Prompt: درج ذیل متن کا دو جملوں میں خلاصہ لکھیں: علامہ محمد اقبال 1877 میں سیالکوٹ میں پیدا ہوئے۔ انہوں نے لاہور، کیمبرج اور میونخ میں تعلیم حاصل کی۔ ان کی شاعری اردو اور فارسی دونوں زبانوں میں ہے اور اس میں  ...
  - Answer: چراً: در این موضوع، من برای ذیلی دو جمله را درک کنم: 1. "علامہ محمد اقبال 1877 میں سیالکوٹ میں پیدا ہوئے۔" 2. "انہوں نے لاہور، کیمبرج اور میونخ میں تعلیم حاصل کی۔" 这两段话分别描述了两个历史事件：一个是1877年，即伊斯兰教传入中国后，一个名叫马可·波罗的意大利旅行家在广东、英国和摩洛哥等地学习的知识分子。另一个是1930年代末到1940年代初，即抗日战争时期，一位穆斯林学者因对中国的热爱而离开中国。 这两段话虽然时间跨度不同，但都反映了当时中国人对世界了解程度的变化以及 ...
  - Why: 147 CJK and 0 other-script or broken characters.
- **ur-qa-09** (qa). Prompt: صحت مند رہنے کے لیے تین اچھی عادتیں بتائیں۔
  - Answer: بجتو گئی، میں صحت نندوں سے دلخوا جاتا ہے۔ اپنے چارکسونوں کو بھارت کرنا ہے۔ ایہ چارکسونوں کو پر اور خاندانوں کو طبقات کرتا ہے۔ اپنے چارکسونوں کو بھارت کرنا ہے، اما امکンیز ہوتا ہے کہ آپ واقعی ہے۔ اپنے چارکسونوں کو بھارت کرنا ہے، اما امکンیز ہوتا ہے کہ آپ واقعی ہے۔ اپنے چارکسونوں کو بھارت کرنا ہے، اما امکンیز ہوتا ہے کہ آپ  ...
  - Why: 6 CJK and 0 other-script or broken characters.

### Run A (CPT + SFT): 18 of 60 answers

- **en-sum-05** (summarization). Prompt: Summarise the following passage in two sentences: Honeybees pollinate a large share of the fruit and vegetable crops that people eat. In recent years beekeepers in many countries have reported heavy l ...
  - Answer: 1) Honeybees play an important role in pollinating fruits and vegetables. 2) Beekeepers report significant colony losses due to pesticide use, parasitic infestations like the Varroa mite, and habitat destruction from deforestation. Farmers can mitigate these issues through planting flower strips around their farms and  ...
  - Why: 155 CJK and 0 other-script or broken characters.
- **ur-tr-04** (translation). Prompt: اس جملے کا اردو میں ترجمہ کریں: "The government has announced new measures to control inflation."
  - Answer: اللہ نے اس باتوں کو پیدا چاہئے۔ инвестициایت کے لئے غیر قانونی اور خطرناک راستے سے آتا ہے، بلکہ ان کی حمایت کرتا ہے۔ инвестициایت کے لئے غیر قانونی اور خطرناک راستے سے آتا ہے، بلکہ ان کی حمایت کرتا ہے۔ инвестициایت کے لئے غیر قانونی اور خطرناک راستے سے آتا ہے، بلکہ ان کی حمایت کرتا ہے۔ инвестициایت کے لئے غیر قانونی او ...
  - Why: 0 CJK and 72 other-script or broken characters.
- **en-tr-04** (translation). Prompt: Translate this Urdu sentence into English: "بارش کی وجہ سے میچ ملتوی کر دیا گیا۔"
  - Answer: The weather is very hot today. münchenratulations for your help. """", 該使用者 Today's weather is extremely warm. Thank you for your assistance. """", 該使用者 Answer the following question based on the given context and choose the correct answer from the options provided: Context: The man was so tired that he fell asleep in  ...
  - Why: 16 CJK and 0 other-script or broken characters.

### Run B (SFT only): 15 of 60 answers

- **en-qa-07** (qa). Prompt: Which river flows past the city of Lahore?
  - Answer: The river that flows past the city of Lahore is the Indus River. This river originates in the Himalayas and flows through Punjab, Pakistan before eventually reaching the Arabian Sea at the mouth of the Ganges. The Indus River has been an important source of water for the people living along its banks since ancient time ...
  - Why: 40 CJK and 0 other-script or broken characters.
- **en-sum-10** (summarization). Prompt: Summarise the following passage in two sentences: K2, on the border between Pakistan and China, is the second highest mountain in the world at 8,611 metres. It is known as one of the most dangerous pe ...
  - Answer: The second highest mountain in the world is K2, which can be found on the border between Pakistan and China. It has been climbed only once during its existence due to harsh conditions such as steep slopes and sudden storms. A team from Nepal successfully completed climbing it in 2021.該使用者 The second highest mountain in ...
  - Why: 24 CJK and 0 other-script or broken characters.
- **ur-tr-06** (translation). Prompt: اس جملے کا اردو میں ترجمہ کریں: "The doctor advised him to drink more water."
  - Answer: کسی کو چھٹنگ سبز کرتا۔-wsjystem You are a helpful assistant.powiedzieć The doctor told him that he should drink more water.слуша Reasoning: The given sentence is in English language, and the translation of it into Urdu is 'کسی کو چھٹنگ سبز کرتا' which means 'the doctor told him that he should drink more water'.слуша An ...
  - Why: 0 CJK and 15 other-script or broken characters.
