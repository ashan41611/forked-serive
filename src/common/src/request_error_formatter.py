from typing import Union


class FormattedException:
    def __init__(self, exception: Exception):
        self.name = type(exception).__name__
        self.message = str(exception)
        self.response = exception.response if hasattr(exception, 'response') else None
        self.status_code = self.response.status_code if self.response else None
        self.details = self.__get_error_details()

    def __get_error_details(self) -> Union[dict, str]:
        if self.response:
            try:
                return self.response.json()
            except ValueError:
                return self.response.text
        return "No response received"

    def __str__(self):
        return f"Exception: {self.name}, Message: {self.message}, Response: {self.response}, StatusCode: {self.status_code}, Details: {self.details}"
