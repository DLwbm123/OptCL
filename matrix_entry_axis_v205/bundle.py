from direction import root
from adapter import Matrix as Base,Operator as Kernel,loop,original
from direction import Rule


class Operator(Kernel):
    block=Rule


class Matrix(Base):
    operator=Operator
