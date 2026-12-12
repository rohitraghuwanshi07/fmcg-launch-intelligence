import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import App from "./App";
test("shows the sign-in screen when logged out", () => {
  localStorage.clear();
  render(<MemoryRouter><App /></MemoryRouter>);
  expect(screen.getByRole("heading", { name: /sign in/i })).toBeTruthy();
});
