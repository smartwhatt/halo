# Representative examples (selected checkpoint, greedy decoding)

The clean-test rows are originally well-posed (question phrasing matches the answer type). The legacy rows show the old
contract where a yes/no-phrased question carries a direction-valued gold answer: a literal `ใช่/ไม่ใช่` answer is
semantically reasonable but scores zero under the strict legacy metric — exactly the defect the v1.1.0 release repairs.

## Rendered direction — success

- source/domain: `rendered` / `rendered`; answer type: `direction`; question id: `rendered:sp3d_easy_000080:easy`
- question: เมื่อมองจากมุมกล้อง ทรงกระบอกสีฟ้า อยู่ทางซ้ายหรือทางขวาของ ทรงกระบอกสีม่วง
- gold answer: ทรงกระบอกสีม่วง -> ทรงกระบอกสีฟ้า (ทรงกระบอกสีฟ้า อยู่ทางขวาของ ทรงกระบอกสีม่วง)
- parsed prediction: `ทางขวา` (strict correct: True, compliant: True)
- completion: จากภาพที่เห็น ทรงกระบอกสีฟ้าอยู่ทางขวาของทรงกระบอกสีม่วง </think>  ทรงกระบอกสีฟ้า อยู่ทางขวาของ ทรงกระบอกสีม่วง  <answer>ทางขวา</answer>

## Real direction — success

- source/domain: `real` / `thai_real`; answer type: `direction`; question id: `real:qa_007e23deb3722fc4`
- question: ช้างอยู่ทางด้านขวาหรือซ้ายของแหล่งน้ำในภาพนี้?
- gold answer: ด้านขวา
- parsed prediction: `ขวา` (strict correct: True, compliant: True)
- completion: จากภาพที่เห็น ช้างยืนอยู่กลางแหล่งน้ำหรือลำธารที่มีน้ำไหลผ่าน โดยตัวช้างอยู่ทางฝั่งขวาของภาพ ส่วนฝั่งซ้ายเป็นตลิ่งที่มีหญ้าขึ้นหนาแน่น ดังนั้นเมื่อพิจารณาตำแหน่งของช้างเทียบกับแหล่งน้ำโดยรวม ช้างจะอยู่ทางขวาของแหล่งน้ำในมุมมองของภาพ </think>  ช้างอยู่ทางขวาของแหล่งน้ำในภาพนี้ เพราะตัวช้างยืนอยู่ฝั่งขวาของลำธาร ในขณะที่ฝั่งซ้ายเป็นตลิ่งที่มีหญ้าขึ้นหนาแน่น  <answer>ขวา</answer>

## Rendered ordering — failure

- source/domain: `rendered` / `rendered`; answer type: `ordered`; question id: `rendered:sp3d_easy_000000:hard`
- question: วัตถุทั้งหมดในภาพเรียงจากซ้ายไปขวาได้อย่างไร
- gold answer: ปริซึมสามเหลี่ยมสีเขียว -> ลูกบาศก์สีชมพู -> ทรงกลมสีน้ำตาล (เรียงจากซ้ายไปขวา)
- parsed prediction: `วัตถุสีเขียว -> วัตถุสีชมพู -> วัตถุสีน้ำตาล` (strict correct: False, compliant: True)
- completion: จากภาพที่เห็นมีวัตถุสามชิ้นเรียงกันจากซ้ายไปขวา 1. วัตถุสีเขียว (ทรงสี่หน้าหรือพีระมิด) อยู่ทางซ้ายสุด 2. วัตถุสีชมพู (ลูกบาศก์) อยู่ถัดไปทางขวาของวัตถุสีเขียว 3. วัตถุสีน้ำตาล (ทรงกลม) อยู่ทางขวาสุด  ดังนั้น ลำดับจากซ้ายไปขวาคือ วัตถุสีเขียว -> วัตถุสีชมพู -> วัตถุสีน้ำตาล </think>  วัตถุทั้งหมดในภาพเรียงจากซ้ายไปขวาเป็น วัตถุสีเขียว -> วัตถุสีชมพู -> วัตถุสีน้ำตาล (วัตถุสีเขียวอยู่ทางซ้ายของ วัตถุสีชมพู และ วัตถุสีชมพูอยู่ทางซ้ายของ วัตถุสีน้ำตาล)  <answer>วัตถุสีเขียว -> วัตถุสีชมพู -> วัตถุสีน้ำตาล</answer>

## Legacy contract — yes/no-phrased direction, literal answer

- source/domain: `real` / `thai_real`; answer type: `direction`; question id: `real:qa_01739ee622ab6794`
- question: แม่น้ำอยู่ทางด้านซ้ายของหมู่บ้านนี้หรือไม่?
- gold answer: ด้านซ้าย
- parsed prediction: `ไม่ใช่` (strict correct: False, compliant: True)
- completion: จากภาพที่เห็นมีแม่น้ำสายใหญ่ไหลผ่านกลางภาพ และหมู่บ้านหรือชุมชนตั้งอยู่ทั้งสองฝั่งของแม่น้ำ โดยฝั่งซ้ายของภาพมีบ้านเรือนและพื้นที่สีเขียวอยู่ติดกับแม่น้ำ ดังนั้นเมื่อพิจารณาจากมุมมองของภาพแล้ว หมู่บ้านจึงอยู่ทางซ้ายของแม่น้ำ ไม่ใช่แม่น้ำอยู่ทางซ้ายของหมู่บ้าน  สรุปคือ คำตอบคือ "ไม่ใช่" เพราะหมู่บ้านตั้งอยู่ทั้งสองฝั่งของแม่น้ำ และฝั่งซ้ายของภาพเป็นส่วนของหมู่บ้าน </think>  ไม่ใช่ เพราะจากภาพจะเห็นหมู่บ้านตั้งอยู่ทั้งสองฝั่งของแม่น้ำสายใหญ่ที่ไหลผ่านกลางภาพ  <answer>ไม่ใช่</answer>

## Legacy contract — yes/no-phrased direction, annotation-convention answer

- source/domain: `real` / `thai_real`; answer type: `direction`; question id: `real:qa_0c6be17e0a1dd4f6`
- question: ต้นไม้ต้นนี้อยู่ด้านบนหรือด้านล่างของพุ่มไม้นี้หรือไม่?
- gold answer: ด้านบน
- parsed prediction: `ด้านบน` (strict correct: True, compliant: True)
- completion: จากภาพที่เห็นมีต้นไม้ใหญ่ต้นหนึ่งตั้งอยู่บริเวณกลางภาพด้านบน ส่วนพุ่มไม้หรือดอกไม้ต่างๆ นั้นอยู่ด้านล่างตามแนวหลุมศพ เมื่อพิจารณาตำแหน่งในภาพแล้ว ต้นไม้ใหญ่ต้นนี้จึงอยู่ด้านบนของพุ่มไม้เหล่านั้น </think>  ต้นไม้ต้นนี้อยู่ด้านบนของพุ่มไม้  <answer>ด้านบน</answer>

