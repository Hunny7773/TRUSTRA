class UserNotFoundError(Exception):
    pass


class UserAlreadyExistsError(Exception):
    pass


class UserEmailAlreadyExistsError(Exception):
    pass


class InactiveUserError(Exception):
    pass


class EventAlreadyExistsError(Exception):
    pass