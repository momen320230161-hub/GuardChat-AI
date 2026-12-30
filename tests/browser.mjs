import assert from 'node:assert/strict'
import { mkdir } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'

const require = createRequire(import.meta.url)
let playwright
try {
  playwright = require('playwright-core')
} catch {
  playwright = require('../.vendor-browser/node_modules/playwright-core')
}
const browser = await playwright.chromium.launch({
  channel: 'chrome',
  executablePath: process.env.GUARDCHAT_CHROME || undefined,
  headless: true,
})
const output = fileURLToPath(new URL('../results/audit/', import.meta.url))
await mkdir(output, { recursive: true })
const page = await browser.newPage({ viewport: { width: 1420, height: 930 } })
const failures = []
page.on('pageerror', error => failures.push(error.message))
const base = process.env.GUARDCHAT_URL || 'http://127.0.0.1:8000'
try {
  await page.goto(base)
  await page.getByRole('heading', { name: 'Conversation lab' }).waitFor()
  await page.getByRole('button', { name: /[56] models ready/ }).waitFor()
  await page.screenshot({ path: output + 'browser-desktop.png', fullPage: true })
  await page.getByRole('button', { name: 'Try a contextual example' }).click()
  await page.getByText('People from that community are welcome here.', { exact: false }).waitFor()
  await page.getByRole('button', { name: 'Explain score' }).waitFor()
  await page.getByRole('button', { name: 'Explain score' }).click()
  await page.getByRole('heading', { name: 'Score impact' }).waitFor()
  await page.getByRole('button', { name: 'View context' }).click()
  await page.getByRole('group', { name: 'Interactive conversation graph' }).waitFor()
  await page.screenshot({ path: output + 'browser-graph.png', fullPage: true })
  await page.getByRole('button', { name: 'Analytics', exact: true }).click()
  await page.getByRole('heading', { name: 'Held-out identity-directed abuse evaluation' }).waitFor()
  await page.getByRole('table').getByRole('rowheader', {name: 'DistilBERT + R-GCN', exact: true}).waitFor()
  await page.getByRole('button', { name: 'Conversation', exact: true }).click()
  for (const model of ['TF-IDF + logistic regression', 'Text-only DistilBERT', 'Sequential DistilBERT', 'DistilBERT + GraphSAGE', 'DistilBERT + R-GCN']) {
    await page.getByRole('checkbox', { name: model, exact: true }).check()
  }
  await page.getByRole('button', { name: 'Participant B', exact: true }).click()
  await page.getByRole('textbox', { name: 'Message' }).fill('Contact support@example.org to discuss the rule.')
  await page.getByRole('button', { name: 'Send', exact: true }).click()
  await page.getByText('Contact [redacted] to discuss the rule.').waitFor()
  await page.getByRole('meter').nth(5).waitFor()
  await page.getByText('HateXplain language assessment', {exact: false}).click()
  await page.getByText('Offensive language', {exact: true}).first().waitFor()
  await page.screenshot({ path: output + 'browser-active.png', fullPage: true })
  await page.getByRole('button', { name: 'DistilBERT + GraphSAGE', exact: true }).click()
  await page.getByRole('button', { name: 'Explain score', exact: true }).click()
  await page.getByRole('heading', { name: 'Graph relation impact' }).waitFor()
  await page.getByRole('textbox', {name: 'Message'}).fill('I will kill you')
  await page.getByRole('button', {name: 'Send', exact: true}).click()
  const threat = page.getByRole('region', {name: 'Threatening language assessment'})
  await threat.getByText('Review recommended', {exact: true}).waitFor()
  await threat.getByRole('button', {name: 'Explain threat score'}).click()
  await page.getByRole('heading', {name: 'Score impact'}).waitFor()
  await page.screenshot({ path: output + 'browser-threat.png', fullPage: true })
  const review = page.getByLabel('Review decision')
  const reviewed = await review.count()
  if (reviewed) {
    await review.selectOption('False positive')
    assert.equal(await review.inputValue(), 'False positive')
  }
  await page.getByRole('button', { name: 'Clear chat', exact: true }).click()
  await page.getByRole('heading', { name: 'Start a conversation' }).waitFor()
  assert.equal(await page.getByText('support@example.org').count(), 0)
  await page.setViewportSize({width: 390, height: 844})
  await page.screenshot({ path: output + 'browser-mobile.png', fullPage: true })
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth))
  for (const text of ['Thanks for helping.', 'That was a stupid decision.', 'I reject what the earlier comment said.',
    'They wrote "leave them out", and I disagree.', 'I will hurt you if you come back.']) {
    const response = await page.request.post(base + '/api/analyze', {data: {
      turns: [{id:'context', speaker:'A', text:'Everyone belongs here.'},
        {id:'target', speaker:'B', text, reply_to:'context'}],
      models: ['tfidf', 'text', 'sequence', 'sage', 'rgcn'],
    }})
    assert.equal(response.status(), 200)
    const result = await response.json()
    assert.equal(result.predictions.length, 5)
    assert(result.predictions.every(item => item.score >= 0 && item.score <= 1))
  }
  assert.deepEqual(failures, [])
  console.log('PASS desktop and mobile layout, chat, model comparisons, attribution, graph, analytics, redaction, independent threat alert, session reset and five input scenarios.')
  console.log('Flagged-message decision exercised:', Boolean(reviewed))
} finally {
  await browser.close()
}
