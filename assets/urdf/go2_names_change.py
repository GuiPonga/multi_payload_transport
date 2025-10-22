
import xml.etree.ElementTree as ET

def modify_urdf_names(input_file, output_file):
    tree = ET.parse(input_file)
    root = tree.getroot()

    # Update link names
    for link in root.findall('link'):
        name = link.get('name')
        if name:
            link.set('name', name + '_r0')

    # Update joint names and their child/parent links
    for joint in root.findall('joint'):
        name = joint.get('name')
        if name:
            joint.set('name', name + '_r0')

        parent = joint.find('parent')
        if parent is not None and parent.get('link'):
            parent.set('link', parent.get('link') + '_r0')

        child = joint.find('child')
        if child is not None and child.get('link'):
            child.set('link', child.get('link') + '_r0')

    # Write to output file
    tree.write(output_file)

if __name__ == '__main__':
    # Example usage
    modify_urdf_names('go2.urdf', 'go2_r0.urdf')
