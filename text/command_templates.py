# command_templates.py

TEMPLATES = {
    "pick": [
        "pick the {object}",
        "grab the {object}",
        "reach the {object} and pick it up",
        "close the gripper to grasp the {object}"
    ],

    "move": [
        "move to the {location}",
        "move toward the {location}",
        "move above the {object}",
        "move forward"
    ],

    "place": [
        "place the object on the {location}",
        "move to the {location} and release",
        "put it down at the {location}"
    ],

    "gripper_open": [
        "open the gripper",
        "release the object",
        "loosen the gripper"
    ],

    "gripper_close": [
        "close the gripper",
        "tighten the grip",
        "prepare to grasp"
    ]
}

def render(template_group, object_name="object", location="target"):
    
    import random
    temp = random.choice(TEMPLATES[template_group])
    return temp.format(object=object_name, location=location)


if __name__ == "__main__":
    print(render("pick", object_name="cube"))
    print(render("move", location="goal"))
