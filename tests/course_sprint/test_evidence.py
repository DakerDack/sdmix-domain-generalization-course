import hashlib
import json
from pathlib import Path
import unittest
from zipfile import ZipFile
import xml.etree.ElementTree as ET


class DeliveryEvidenceTests(unittest.TestCase):
    def test_public_evidence_matches_manifest_and_stays_bounded(self):
        rows=Path('artifacts/course_sprint/evidence.sha256').read_text(encoding='utf8').splitlines()
        self.assertGreater(len(rows),100)
        for row in rows:
            expected,name=row.split('  ',1)
            p=Path(name)
            self.assertTrue(p.is_file(),name)
            self.assertLess(p.stat().st_size,5*1024*1024)
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),expected,name)

    def test_real_deck_report_and_negative_matrix_are_present(self):
        root=Path('reports/deliverables')
        with ZipFile(root/'SDMix团队正式汇报.pptx') as z:
            names=z.namelist()
            slides=[p for p in names if p.startswith('ppt/slides/slide') and p.endswith('.xml')]
            self.assertEqual(len(slides),12)
            charts=[p for p in names if p.endswith('.xml') and
                    ET.fromstring(z.read(p)).tag=='{http://schemas.openxmlformats.org/drawingml/2006/chart}chartSpace']
            self.assertEqual(len(charts),3)
            self.assertGreaterEqual(len([p for p in names if p.endswith('.xlsx')]),3)
        with ZipFile(root/'负责人个人报告初稿.docx') as z:
            text=''.join(ET.fromstring(z.read('word/document.xml')).itertext())
            self.assertIn('原NPY',text)
            self.assertIn('6000',Path('docs/07_reports_and_presentation.md').read_text(encoding='utf8'))
            self.assertGreater(len(text),6000)
        summary=json.loads(Path('artifacts/course_sprint/exploratory_summary.json').read_text(encoding='utf8'))
        self.assertEqual(summary['formal_fits'],24)
        self.assertEqual(summary['smokes'],2)
        self.assertFalse(summary['SDMix_both_directions_robust'])
        self.assertEqual(json.loads(Path('reports/shared/material_build.json').read_text(encoding='utf8'))['personal_confirmation'],'PENDING')


if __name__=='__main__':unittest.main()
