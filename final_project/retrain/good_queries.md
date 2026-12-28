# Queries for the demo (Run A v2)

The task was to list 8 to 10 prompts where Run A v2 answers well: correct, in the right language, and stopping by itself.
**None of the 60 evaluation prompts meets all three.** Run A v2 stopped by itself on 0 of 60 prompts: every answer runs to the 384-token limit, and after the first sentence or two it usually turns into repeated lines or junk (`""""`, `FilterWhere`, stray Chinese or Japanese). It also got all 9 Urdu QA prompts that have a reference wrong.
The 10 below are the closest: the start of the answer is correct and in the right language. Each line says what goes wrong after that. Answers are cut at 300 characters.
Until runs A and B are retrained so that they stop (see RESULTS.md), the old Run A or Qwen2.5-0.5B-Instruct is the safer choice for a live demo.

## 1. en-qa-05

**Prompt:** What is the largest planet in our solar system?

**Run A v2 (first 300 characters):** The largest planet in our solar system, by mass and diameter, is Jupiter. It has an average radius of 139,054 kilometers (86,270 miles) and an equatorial circumference of approximately 11 million kilometers (69,000 miles). Its diameter is about 142,000 kilometers (87,000 miles), making it one of the…

**Note:** Right answer (Jupiter) in the first sentence; the sizes that follow are wrong and it does not stop.

## 2. en-qa-03

**Prompt:** Which gas do plants take in from the air during photosynthesis?

**Run A v2 (first 300 characters):** Plants take in carbon dioxide (CO2) and water (H2O) from the air during photosynthesis to produce glucose, which is used as an energy source for their growth and development.  Carbon dioxide (CO2) is taken into the plant through its leaves or stomata, where it diffuses out of the leaf cells and ente…

**Note:** Right (carbon dioxide); also says water comes from the air, which is wrong; does not stop.

## 3. en-qa-10

**Prompt:** In which year did Pakistan become an independent country?

**Run A v2 (first 300 characters):** Pakistan became an independent country in 1947, after the end of World War II and the establishment of the United Nations. The country gained independence from Britain on December 26, 1947, with its capital city being Karachi. However, it was not until 1950 that the first elections were held to elec…

**Note:** Right year (1947); then a wrong date (26 December) and does not stop.

## 4. en-tr-09

**Prompt:** Translate this Urdu sentence into English: "محنت کے بغیر کامیابی ممکن نہیں۔"

**Run A v2 (first 300 characters):** Without hard work, success is impossible.FilterWhere Answer: Without hard work, success is impossible.FilterWhere Answer: Without hard work, success is impossible.FilterWhere Answer: Without hard work, success is impossible.FilterWhere Answer: Without hard work, success is impossible.FilterWhere Ans…

**Note:** Right translation in the first sentence; then repeats it with "FilterWhere Answer:" until the token limit.

## 5. en-tr-02

**Prompt:** Translate this Urdu sentence into English: "بازار میں آج بہت رش تھا۔"

**Run A v2 (first 300 characters):** The market is very busy today.FilterWhere Answer: The market was extremely crowded yesterday.FilterWhere Answer: The market was bustling with activity yesterday.FilterWhere Answer: The market was full of people yesterday.FilterWhere Answer: The market was jammed with customers yesterday.FilterWhere …

**Note:** Close translation ("is very busy" for "was very crowded"); then repeats variants.

## 6. en-qa-08

**Prompt:** Give three practical tips for saving electricity at home.

**Run A v2 (first 300 characters):** 1. Use Energy-Efficient Appliances: One of the most effective ways to save electricity is by using energy-efficient appliances and electronics in your home. These appliances consume less power, resulting in lower utility bills.  2. Install Smart Thermostats: A smart thermostat can help you control y…

**Note:** Sensible energy-saving tips (no reference to check against); does not stop.

## 7. en-sum-09

**Prompt:** Summarise the following passage in two sentences: Vaccines train the immune system to recognise a germ without causing the disease. When a vaccinated person later meets the real germ, the body can fight it off quickly. Vaccination programmes have eliminated smallpox and greatly reduced diseases such as measles and polio. When enough people in a community are vaccinated, even those who cannot be vaccinated are protected, which is known as herd immunity.

**Run A v2 (first 300 characters):** 1) Vaccinations train the immune system to recognize a germ without causing the disease. 2) A vaccine programme has eradicated smallpox and significantly decreased other diseases like measles and polio. Herd immunity occurs when sufficient numbers of people are vaccinated, allowing them to protect e…

**Note:** Facts right, but a numbered list instead of two sentences; does not stop.

## 8. en-sum-08

**Prompt:** Summarise the following passage in two sentences: The Silk Road was a network of trade routes that connected China with Central Asia, the Middle East and Europe for more than a thousand years. Merchants carried silk, spices, paper and precious metals along it, usually passing goods from one trader to the next rather than travelling the whole way. Ideas, religions and technologies also spread along these routes. Cities such as Samarkand and Kashgar grew rich as stops on the journey.

**Run A v2 (first 300 characters):** 1) The Silk Road was an ancient trade route connecting China, Central Asia, the Middle East, and Europe. 2) It facilitated the exchange of goods like silk, spices, paper, and precious metals between traders who traveled together instead of traveling all the way.  In summary: The Silk Road was a long…

**Note:** Facts right, but a numbered list instead of two sentences; does not stop.

## 9. ur-sum-06

**Prompt:** درج ذیل متن کا دو جملوں میں خلاصہ لکھیں: بادشاہی مسجد لاہور میں واقع ہے اور اسے مغل بادشاہ اورنگزیب عالمگیر نے 1673 میں تعمیر کروایا تھا۔ یہ مسجد سرخ پتھر سے بنی ہے اور اس کے سفید سنگ مرمر کے گنبد دور سے نظر آتے ہیں۔ کئی سو برس تک یہ دنیا کی سب سے بڑی مسجد رہی۔ آج یہ پاکستان کی اہم سیاحتی جگہوں میں شامل ہے اور ہر سال ہزاروں لوگ اسے دیکھنے آتے ہیں۔

**Run A v2 (first 300 characters):** بادشاہی مسجد لاہور میں واقع ہے اور اسے مغل بادشاہ اورنگزیب عالمگیر نے 1673 میں تعمیر کروایا تھا۔ یہ مسجد سرخ پتھر سے بنی ہے اور اس کے سفید سنگ مرمر کے گنبد دور سے نظر آتے ہیں۔ کئی سو برس تک یہ دنیا کی سب سے بڑی مسجد رہی۔ آج یہ پاکستان کی اہم سیاحتی جگہوں میں شامل ہے اور ہر سال ہزاروں لوگ اسے دیکھنے …

**Note:** Urdu, facts right, but it copies the passage instead of summarising; does not stop.

## 10. ur-sum-10

**Prompt:** درج ذیل متن کا دو جملوں میں خلاصہ لکھیں: علامہ محمد اقبال 1877 میں سیالکوٹ میں پیدا ہوئے۔ انہوں نے لاہور، کیمبرج اور میونخ میں تعلیم حاصل کی۔ ان کی شاعری اردو اور فارسی دونوں زبانوں میں ہے اور اس میں خودی اور مسلمانوں کی بیداری کا پیغام ملتا ہے۔ 1930 کے خطبہ الہ آباد میں انہوں نے مسلمانوں کے لیے الگ وطن کا تصور پیش کیا۔ ان کا انتقال 1938 میں ہوا۔

**Run A v2 (first 300 characters):** علامہ محمد اقبال 1877 میں سیالکوٹ میں پیدا ہوئے۔ انہوں نے لاہور، کیمبرج اور میونخ میں تعلیم حاصل کی۔ ان کی شاعری اردو اور فارسی دونوں زبانوں میں ہے اور اس میں خودی اور مسلمانوں کی بیداری کا پیغام ملتا ہے۔ 1930 کے خطبہ الہ آباد میں انہوں نے مسلمانوں کے لیے الگ وطن کا تصور پیش کیا۔ ان کا انتقال 1938 م…

**Note:** Urdu, facts right, but it copies the passage instead of summarising; does not stop.
