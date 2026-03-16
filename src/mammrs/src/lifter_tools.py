# define function/functions llm can call
# 1. create a "tools" list; this will be a List[Dict]; each dict defines a function

# 2. each dict will have two keys; a) type: function
#                                  b) function: Dict

# 3. each function dict will also have two keys a) name: name of function to call
#                                               b) description: description of function
#                                               c) parameters: Dict

# 4. each parameter dict will also have two keys a) type: what llm will return (function args as a dict) so 'object'
#                                                b) properties: Dict
#                                                c) force to follow provided schema by required(list of arguments,
#                                                   strict:True and additionalParameters:False)

# 5. each property dict will also info about func arguments a) 'name of argument': {'type': 'Datatype', 'description':'text'}

# TODO replace drama with something more generic
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_info_of_the_cast",
            "description": "Get the names of the roles in this drama and gender of the actors",
            "parameters": {
                "type": "object",
                "properties": {
                    "drama_name": {
                        "type": "string",
                        "description": "Name of the drama",
                    },
                    "source_language": {
                        "type": "string",
                        "description": "Major language spoken in the drama",
                    },
                },
                "required": ["drama_name", "source_language"],
                "strict": True,
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_previous_dialogues",
            "description": "get a list of transcriptions/dialogues from dialogue \
                number chosen to current dialogue number",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_dialogue": {
                        "type": "integer",
                        "description": "The dialogue number from which to start \
                            getting transcriptions/dialogues. Lowest number if 1.",
                    }
                },
                "required": ["start_dialogue"],
                "strict": True,
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_next_dialogues",
            "description": "get a list of transcriptions/dialogues from current \
                dialogue number to chosen dialogue number",
            "parameters": {
                "type": "object",
                "properties": {
                    "end_dialogue": {
                        "type": "integer",
                        "description": "The dialogue number till which to get \
                                       transcriptions/dialogues. Highest number \
                                        is length of speech segments.",
                    }
                },
                "required": ["end_dialogue"],
                "strict": True,
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_whisper_any_to_english_translation",
            "description": "Returns a translation for the current dialogue achieved \
                from whisper's any-to-english feature",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "strict": True,
                "additionalProperties": False,
            },
        },
    },
]
