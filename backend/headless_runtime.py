"""Skip render-only procedural textures when compiling headless training XML."""
from lxml import etree
import mujoco_py
ORIGINAL_LOAD_XML = mujoco_py.load_model_from_xml
_installed = False

def physics_xml(xml):
    root = etree.fromstring(xml.encode('utf-8') if isinstance(xml,str) else xml)
    sensor=root.find('sensor')
    if sensor is not None and len(sensor):return xml if isinstance(xml,str) else xml.decode('utf-8')
    for node in root.findall('./asset/texture'):
        node.getparent().remove(node)
    for node in root.iter('material'):
        node.attrib.pop('texture',None)
    return etree.tostring(root,encoding='unicode')

def load_xml(xml):
    return ORIGINAL_LOAD_XML(physics_xml(xml))

def install():
    global _installed
    if not _installed:mujoco_py.load_model_from_xml=load_xml;_installed=True

def uninstall():
    global _installed
    mujoco_py.load_model_from_xml=ORIGINAL_LOAD_XML;_installed=False
