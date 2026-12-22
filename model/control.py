from model.steady_state import C_A
from model.cooling import M_DOT_MAX

def feedforward_mass_flow(it_heat, temp_ref, temp_supply, m_dot_max=M_DOT_MAX):
    if temp_ref <= temp_supply:
        raise ValueError("Value error - temp_ref must be greater than temp_supply")
    m_dot = it_heat / (C_A * (temp_ref - temp_supply))
    if m_dot < 0:
        m_dot = 0
    elif m_dot > m_dot_max:
        m_dot = m_dot_max
    return m_dot

class PIController:
    def __init__(self, k_p, k_i, m_dot_max):
        self.integral = 0
        self.k_p = k_p
        self.k_i = k_i
        self.m_dot_max = m_dot_max

    def correction(self, temp_return, temp_ref, step):
        e = temp_return - temp_ref
        self.integral = self.integral + e * step
        
        return self.k_p * e + self.k_i * self.integral