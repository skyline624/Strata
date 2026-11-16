import { render } from '@testing-library/react'
import { expect, test } from 'vitest'
import App from './App'

test('renders App', () => {
  const { container } = render(<App />)
  expect(container.firstChild).not.toBeNull()
})
