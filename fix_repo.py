import pathlib
for p in pathlib.Path('src').rglob('*.py'):
    t = p.read_text(encoding='utf-8')
    t = '\n'.join(l for l in t.splitlines() if not l.strip().startswith('```')) + '\n'
    t = t.replace('models.maet_model ', 'models.maet_architecture ').replace('.maet_model ', '.maet_architecture ')
    t = t.replace('data.seedvii_dataset ', 'data.seedvii_multimodal_dataset ').replace('.seedvii_dataset ', '.seedvii_multimodal_dataset ')
    p.write_text(t, encoding='utf-8')