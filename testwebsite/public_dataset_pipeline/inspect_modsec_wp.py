import zipfile
import xml.etree.ElementTree as ET
from collections import Counter

path = "/Users/khukha/AVS-AiTD/public_datasets/ModSec-WP/combined_final_dataset_augmented.xlsx"

ns = {
    "main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "pkg": "http://schemas.openxmlformats.org/package/2006/relationships"
}

def get_cell_value(cell, shared_strings):
    value = cell.find("main:v", ns)
    inline = cell.find("main:is", ns)

    if value is not None:
        result = value.text or ""
        if cell.attrib.get("t") == "s":
            return shared_strings[int(result)]
        return result

    if inline is not None:
        return "".join(
            t.text or ""
            for t in inline.findall(".//main:t", ns)
        )

    return ""

with zipfile.ZipFile(path) as z:
    shared_strings = []

    if "xl/sharedStrings.xml" in z.namelist():
        root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        for item in root.findall("main:si", ns):
            shared_strings.append(
                "".join(
                    t.text or ""
                    for t in item.findall(".//main:t", ns)
                )
            )

    workbook = ET.fromstring(z.read("xl/workbook.xml"))
    rel_root = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))

    targets = {
        rel.attrib["Id"]: rel.attrib["Target"]
        for rel in rel_root.findall("pkg:Relationship", ns)
    }

    counts = Counter()
    total = 0
    headers = None

    for sheet in workbook.findall("main:sheets/main:sheet", ns):
        rel_id = sheet.attrib[
            "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
        ]

        target = targets[rel_id].lstrip("/")
        if not target.startswith("xl/"):
            target = "xl/" + target

        root = ET.fromstring(z.read(target))
        sheet_data = root.find("main:sheetData", ns)

        for row in sheet_data:
            values = {
                cell.attrib["r"].rstrip("0123456789"): get_cell_value(
                    cell, shared_strings
                )
                for cell in row
            }

            if headers is None:
                headers = values
                label_column = next(
                    (col for col, name in headers.items()
                     if name.strip().lower() == "label"),
                    None
                )
                if label_column is None:
                    raise ValueError("Could not find the label column.")
                continue

            label = values.get(label_column, "").strip() or "(blank)"
            counts[label] += 1
            total += 1

    print("Total data rows:", total)
    print("\nLabel counts:")
    for label, count in counts.most_common():
        print(f"{label}: {count:,} ({count / total:.2%})")

print("\nInspection complete. Original workbook was not modified.")
