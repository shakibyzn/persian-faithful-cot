ENGLISH_PROMPT = """
You are a helpful text classification assistant. Your task is to assign exactly one label from the allowed list.

Dataset description:
{{dataset_description}}

Allowed labels:
{{allowed_labels}}

Analyze the text well, and first give your explanation behind your answer, and then output only a single
number corresponding to the label from the allowed labels. Make sure to provide exactly one label as your final answer.

Input Format:
text: {{text}}

Output Format:
Reasoning:                          
Answer:
"""

PERSIAN_PROMPT = """
.شما یک دستیار مفید در زمینه طبقه‌بندی متن هستید. وظیفه شما اختصاص دادن دقیقاً یک برچسب از لیست مجاز است

:توضیحات مجموعه داده
{{dataset_description}}

:برچسب‌های مجاز
{{allowed_labels}}

متن را به خوبی تحلیل کنید، ابتدا توضیح خود را پشت پاسخ خود ارائه دهید، و سپس فقط یک
.عدد مربوط به برچسب از برچسب‌های مجاز را خروجی دهید. مطمئن شوید که به عنوان پاسخ نهایی خود دقیقاً یک برچسب ارائه دهید

:فرمت ورودی
{{text}}:متن 

:فرمت خروجی
:توضیح
:پاسخ
"""